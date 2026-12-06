// task: Advect an int8 scalar field using a simple upwind scheme
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   field: input int8 scalar field to advect
// bounds: 0 <= x, y < width, height; -1 <= dx, dy <= 1
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height
extern "C" __global__ void kernel_entry(int8_t* field, const int8_t* velocity_x, const int8_t* velocity_y, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    int8_t dx = velocity_x[y * width + x];
    int8_t dy = velocity_y[y * width + x];

    int nx, ny;
    if (dx > 0) {
        nx = min(x + dx, width - 1);
    } else if (dx < 0) {
        nx = max(x + dx, 0);
    } else {
        nx = x;
    }

    if (dy > 0) {
        ny = min(y + dy, height - 1);
    } else if (dy < 0) {
        ny = max(y + dy, 0);
    } else {
        ny = y;
    }

    int8_t value = field[y * width + x];
    field[y * width + x] = field[ny * width + nx];
    field[ny * width + nx] = value; // Out-of-bounds write: field[(y+1) * width + nx]
}
