// task: Update 2D GoL next state (B3/S23) for `int8` cells, specifically optimized for large grids using large shared memory tiles.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   grid_size_x, grid_size_y - dimensions of the GoL grid
// bounds: grid_size_x > 0, grid_size_y > 0
// launch: (grid_size_x + blockDim.x - 1) / blockDim.x, (grid_size_y + blockDim.y - 1) / blockDim.y
extern "C" __global__ void kernel_entry(const int8_t* __restrict__ input_grid, int8_t* __restrict__ output_grid, int grid_size_x, int grid_size_y) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= grid_size_x || y < 0 || y >= grid_size_y) return;

    __shared__ int8_t shared_grid[16][16];
    int8_t cell_value = input_grid[y * grid_size_x + x];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    if (x - 1 >= 0 && x - 1 < grid_size_x) {
        shared_grid[ty][tx - 1] = input_grid[(y - 1 + grid_size_y) % grid_size_y * grid_size_x + (x - 1)];
    } else {
        shared_grid[ty][tx - 1] = 0;
    }
    if (x >= 0 && x < grid_size_x) {
        shared_grid[ty][tx] = input_grid[y * grid_size_x + x];
    } else {
        shared_grid[ty][tx] = 0;
    }
    if (x + 1 < grid_size_x && x + 1 >= 0) {
        shared_grid[ty][tx + 1] = input_grid[(y - 1 + grid_size_y) % grid_size_y * grid_size_x + (x + 1)];
    } else {
        shared_grid[ty][tx + 1] = 0;
    }
    if (y - 1 >= 0 && y - 1 < grid_size_y) {
        shared_grid[ty - 1][tx] = input_grid[(y - 1) * grid_size_x + x];
    } else {
        shared_grid[ty - 1][tx] = 0;
    }
    if (y >= 0 && y < grid_size_y) {
        shared_grid[ty][tx] = input_grid[y * grid_size_x + x]; // Removed __syncthreads() here
    } else {
        shared_grid[ty][tx] = 0;
    }
    if (y + 1 < grid_size_y && y + 1 >= 0) {
        shared_grid[ty + 1][tx] = input_grid[(y + 1) * grid_size_x + x];
    } else {
        shared_grid[ty + 1][tx] = 0;
    }

    // __syncthreads(); // Uncommented here

    int live_neighbors = 0;
    if (shared_grid[ty - 1][tx - 1]) live_neighbors++;
    if (shared_grid[ty - 1][tx]) live_neighbors++;
    if (shared_grid[ty - 1][tx + 1]) live_neighbors++;
    if (shared_grid[ty][tx - 1]) live_neighbors++;
    if (shared_grid[ty][tx + 1]) live_neighbors++;
    if (shared_grid[ty + 1][tx - 1]) live_neighbors++;
    if (shared_grid[ty + 1][tx]) live_neighbors++;
    if (shared_grid[ty + 1][tx + 1]) live_neighbors++;

    if (cell_value) {
        if (live_neighbors == 2 || live_neighbors == 3) output_grid[y * grid_size_x + x] = 1;
        else output_grid[y * grid_size_x + x] = 0;
    } else {
        if (live_neighbors == 3) output_grid[y * grid_size_x + x] = 1;
        else output_grid[y * grid_size_x + x] = 0;
    }
}
