// task: Update 2D GoL next state (B3/S23) for `int8` cells, handling a non-power-of-two grid size efficiently.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int8_t update_cell(int8_t current_state, int live_neighbors) {
    if (current_state == 1 && (live_neighbors == 2 || live_neighbors == 3)) return 1;
    if (current_state == 0 && live_neighbors == 3) return 1;
    return 0;
}

__device__ int count_live_neighbors(int8_t* grid, long long x, long long y, int width, int height) {
    int live_count = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            long long nx = x + i, ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                live_count += grid[ny * width + nx];
            }
        }
    }
    return live_count;
}

extern "C" __global__ void kernel_entry(int8_t* __restrict__ current, int8_t* __restrict__ next, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int live_neighbors = count_live_neighbors(current, x, y, width, height);
        next[y * width + x] = update_cell(current[y * width + x], live_neighbors); // Removed atomic
    }
}
