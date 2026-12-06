// task: Apply NS rules to a multi-lane CA model (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   grid_size: total number of cells in the CA grid
// bounds: grid_size is positive and grid_size <= 2^31 - 1
// launch: gridSize.x * blockDim.x >= grid_size

extern "C" __global__ void kernel_entry(int* ca_grid, int* ca_output, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(grid_size)) return;

    // Neighbors
    int left  = (idx - 1 + grid_size) % grid_size;
    int right = (idx + 1) % grid_size;

    // Neighborhood rule: simple majority voting
    int vote = (ca_grid[left] + ca_grid[idx] + ca_grid[right]) / 3;

    // Apply NS rules: rule A (majority), rule B (alternation)
    if (vote >= 2) {
        ca_output[idx] = 1;
    } else if ((threadIdx.x & 1) == 0) { // Divergent barrier
        ca_output[idx] = 1;
    } else {
        ca_output[idx] = 0;
    }

    __syncthreads(); // Barrier divergence bug
}
