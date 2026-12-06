// task: Update 2D GoL next state (B2456/S245 - "Gnarl") for `int8` cells with Moore neighborhood and fixed boundaries.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int get_cell_value(int8_t* grid, int width, int height, int x, int y) {
    int idx = (y * width + x);
    return grid[idx];
}

__device__ void update_cell(int8_t* grid, int8_t* next_grid, int width, int height, int x, int y) {
    int current = get_cell_value(grid, width, height, x, y);
    int live_neighbors = 0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int nx = x + dx;
            int ny = y + dy;

            // Bounds check
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                live_neighbors += get_cell_value(grid, width, height, nx, ny);
            }
        }
    }

    // Apply GoL rules
    if (current == 1) {
        if (live_neighbors == 2 || live_neighbors == 3) next_grid[y * width + x] = 1;
        else next_grid[y * width + x] = 0;
    } else {
        if (live_neighbors == 3) next_grid[y * width + x] = 1;
        else next_grid[y * width + x] = 0;
    }
}

extern "C" __global__ void kernel_entry(int8_t* grid, int8_t* next_grid, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    update_cell(grid, next_grid, width, height, x, y);
}
