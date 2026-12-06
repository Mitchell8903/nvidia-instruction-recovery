// task: Initialize int population with unique random IDs within a cooperative group.
// injection_type: safe

#include <cuda_runtime.h>

// args:   block_id: the block ID of the current thread's block
// bounds: block_id is non-negative and less than the number of blocks
// launch: one block per grid, threads within a block are contiguous

extern "C" __global__ void kernel_entry(int* population, int block_id) {
    const int tid = threadIdx.x;
    const int num_threads = blockDim.x;

    // Each thread gets a unique ID within the block
    long long global_id = (long long)block_id * num_threads + tid;

    // Ensure global_id is within bounds
    if (global_id < 0 || global_id >= 1073741824) {
        return; // Bounds check, exit if out of valid range
    }

    // Initialize population with unique ID
    population[tid] = static_cast<int>(global_id);
}
