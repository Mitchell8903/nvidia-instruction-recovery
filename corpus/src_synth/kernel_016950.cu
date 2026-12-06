// task: Calculate 2D Margolus CA next state (critter-like rules) for `int8` cells with fixed boundaries.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int8_t calculate_next_state(int8_t cell, int8_t neighbor_sum) {
    if (cell == 0) return 0;
    if (neighbor_sum > 4) return 255;
    if (neighbor_sum == 4) return 127;
    if (neighbor_sum < 4) return 0;
}

extern "C" __global__ void kernel_entry(int8_t *grid, int8_t *new_grid, int width, int height, int padding) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + padding;
    if (idx >= width * height - padding) return;

    int x = idx % width;
    int y = idx / width;

    // Initialize shared memory for neighbors
    __shared__ int8_t s_grid[5][5];
    s_grid[threadIdx.y + 1][threadIdx.x + 1] = grid[y * width + x];

    __syncthreads();

    // Load neighbors into shared memory
    s_grid[threadIdx.y + 0][threadIdx.x + 0] = grid[(y - 1) * width + (x - 1)];
    s_grid[threadIdx.y + 2][threadIdx.x + 0] = grid[(y + 1) * width + (x - 1)];
    s_grid[threadIdx.y + 0][threadIdx.x + 2] = grid[(y - 1) * width + (x + 1)];
    s_grid[threadIdx.y + 2][threadIdx.x + 2] = grid[(y + 1) * width + (x + 1)];
    s_grid[threadIdx.y + 0][threadIdx.x + 1] = grid[y * width + (x - 1)];
    s_grid[threadIdx.y + 2][threadIdx.x + 1] = grid[y * width + (x + 1)];
    s_grid[threadIdx.y + 1][threadIdx.x + 0] = grid[(y - 1) * width + x];
    s_grid[threadIdx.y + 1][threadIdx.x + 2] = grid[(y + 1) * width + x];

    __syncthreads();

    // Calculate neighbor sum
    int8_t neighbor_sum = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (!(i == 0 && j == 0)) {
                neighbor_sum += s_grid[threadIdx.y + i + 1][threadIdx.x + j + 1];
            }
        }
    }

    // Calculate next state
    new_grid[y * width + x] = calculate_next_state(s_grid[2][2], neighbor_sum);
}
