// task: Determine 2D Wireworld next state, producing a grid highlighting areas of high electron density.
// injection_type: war_data_race

#include <cuda_runtime.h>

#define MAX_THREADS_PER_BLOCK 16

__device__ int get_neighbor_count(int* grid, int x, int y, int width, int height) {
    int count = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = x + dx, ny = y + dy;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                count += grid[ny * width + nx];
            }
        }
    }
    return count;
}

__device__ int update_cell(int* current_grid, int x, int y, int width, int height) {
    int state = current_grid[y * width + x];
    int neighbors = get_neighbor_count(current_grid, x, y, width, height);

    if (state == 0) {
        return (neighbors == 2) ? 1 : 0;
    } else if (state == 1) {
        return 1;
    } else if (state == 2) {
        return 3;
    } else if (state == 3) {
        return 0;
    }
    return state;
}

extern "C" __global__ void kernel_entry(int* current_grid, int* next_grid, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int new_state = update_cell(current_grid, x, y, width, height);
    next_grid[y * width + x] = new_state; // Removed __syncthreads()

    __syncthreads();
}
