// task: Propagate 2D Majority Rule CA next state for `int8` cells with Moore neighborhood and reflective boundaries, outputting overall population count.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   cells - input 2D array of int8_t cells
// bounds: width x height, width > 0, height > 0
// launch: (width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y
extern "C" __global__ void kernel_entry(int8_t* cells, int width, int height, int* population_count) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    int8_t center_cell = cells[y * width + x];
    int majority = 0;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = x + dx, ny = y + dy;
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                // Reflective boundary
                nx = (nx + width) % width;
                ny = (ny + height) % height;
            }
            majority += cells[ny * width + nx];
        }
    }

    int8_t next_state = center_cell > 0 ? (majority > 0 ? 1 : -1) : (majority < 0 ? -1 : 1);
    cells[y * width + x] = next_state;

    atomicAdd(population_count, next_state > 0 ? 1 : -center_cell);
}
