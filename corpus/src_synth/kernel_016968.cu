// task: Compute 2D GoL next state (B3/S23) for `int8` cells, with input and output grids swapped for in-place simulation over generations.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int8_t get_cell(int8_t* grid, int width, int x, int y) {
    if (x >= 0 && x < width && y >= 0 && y < width)
        return grid[y * width + x];
    else
        return 0;
}

extern "C" __global__ void kernel_entry(int8_t* in_grid, int8_t* out_grid, int width) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= width)
        return;

    int live_neighbors = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0)
                continue;
            live_neighbors += get_cell(in_grid, width, x + dx, y + dy);
        }
    }

    int current_state = get_cell(in_grid, width, x, y);
    __syncthreads(); // Remove this barrier to introduce the WAR race
    if (current_state == 1) {
        out_grid[y * width + x] = (live_neighbors == 2 || live_neighbors == 3) ? 1 : 0;
    } else {
        out_grid[y * width + x] = (live_neighbors == 3) ? 1 : 0;
    }
}
