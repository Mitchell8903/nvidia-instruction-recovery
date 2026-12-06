// task: Perform a block-level atomic update for global statistics (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   stats: pointer to int in global memory where the statistic is stored
// bounds: stats points to a valid location in global memory
// launch: threads per block should be less than or equal to 512

extern "C" __global__ void kernel_entry(int* stats) {
    // Initialize shared memory
    extern __shared__ int shared_stats[];
    int tid = threadIdx.x;
    if (tid < blockDim.x) {
        shared_stats[tid] = *stats; // Replaced atomicAdd with plain write
    }
    __syncthreads();

    // Perform block-level update
    shared_stats[tid] += 1; // Example operation: increment by 1

    // Write back to global memory
    *stats = shared_stats[tid]; // Replaced atomicAdd with plain write
}
