// task: Rebuild hashed grid for agent positions (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dev_grid: output grid of integers, size [grid_size], initialized to -1
// bounds: grid_size > 0
// launch: grid_size is multiple of blockDim.x

extern "C" __global__ void kernel_entry(int* dev_grid, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    // Removed __syncthreads()
    dev_grid[idx] = idx;  // WAR: Writing before reading
}
