// task: Update the grid for adaptive mesh refinement (int, subdivision).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* grid, int* old_grid, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    int x = static_cast<int>(idx % width);
    int y = static_cast<int>(idx / width);

    grid[idx] = old_grid[idx]; // Removed __syncthreads() here
    if (old_grid[idx] == 1) {
        grid[idx] = 2; // Mark for refinement
        if (x > 0 && x < width - 1) {
            grid[idx - 1] = 2;
            grid[idx + 1] = 2;
        }
        if (y > 0 && y < height - 1) {
            grid[idx - width] = 2;
            grid[idx + width] = 2;
        }
    }
}
