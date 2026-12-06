// task: Initialize int population from a pre-defined set of building blocks.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* population,
    const int* building_blocks,
    int block_size,
    int num_blocks) {
    
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int bid = blockIdx.y * gridDim.x + blockIdx.x;

    if (tid < block_size && bid < num_blocks) {
        int index = bid * block_size + tid;
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        population[index] = building_blocks[tid];
    }
}
