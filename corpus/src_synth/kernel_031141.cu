// task: Trace header update (e.g., update X,Y coordinates), integer types
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x_in: input x coordinate, y_in: input y coordinate, dx: change in x, dy: change in y, x_out: output x coordinate, y_out: output y coordinate
// bounds: 0 <= x_in, y_in, x_out, y_out < grid size (assumed uniform for all blocks)
// launch: Any valid grid and block configuration

__device__ void update_coordinates(int x_in, int y_in, int dx, int dy, int* x_out, int* y_out) {
    *x_out = x_in + dx;
    *y_out = y_in + dy;

    // Bounds check
    if (*x_out < 0 || *x_out >= gridDim.x * blockDim.x ||
        *y_out < 0 || *y_out >= gridDim.y * blockDim.y) {
        *x_out = x_in;
        *y_out = y_in;
    }
}

extern "C" __global__ void kernel_entry(int* x, int* y, int* dx, int* dy, int* x_new, int* y_new) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx < gridDim.x * blockDim.x && idx < gridDim.y * blockDim.y) {
        update_coordinates(x[idx], y[idx], dx[idx], dy[idx], &x_new[idx], &y_new[idx]);
    }
}
