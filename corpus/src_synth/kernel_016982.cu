// task: Compute 2D GoL next state (B125/S36 - "Conway's Critters") for `int8` cells with Moore neighborhood and periodic boundaries.
// injection_type: safe

#include <cuda_runtime.h>

__device__ int8_t get_cell(int8_t* grid, int width, int height, int x, int y) {
    return grid[(y + height) % height * width + (x + width) % width];
}

extern "C" __global__ void kernel_entry(
    int8_t* in_grid,
    int8_t* out_grid,
    int width,
    int height
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    int neighbors = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            neighbors += get_cell(in_grid, width, height, idx + dx, idy + dy);
        }
    }

    out_grid[idy * width + idx] = (neighbors == 3 || (in_grid[idy * width + idx] != 0 && neighbors == 2)) ? 1 : 0;
}
