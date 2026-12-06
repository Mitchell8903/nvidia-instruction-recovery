// task: Generate random short values for gene initialization.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed value for PRNG
// bounds: seed must be non-negative
// launch: grid-stride loop; no shared memory needed

__device__ short next_random(short seed) {
    return (seed * 214013 + 2531011) >> 16;
}

extern "C" __global__ void kernel_entry(short* genes, int num_genes, short seed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(num_genes)) {
        short next_seed = next_random(seed);
        genes[idx] = next_seed;  // Removed __syncthreads() here
    }
}
