// task: Sample `int32_t` from a discrete uniform distribution over a large range (per thread)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   rng_seed: seed for random number generator, [0, 4294967295]
// bounds: gridDim.x * blockDim.x <= 2^31 - 1, launch with large enough blocks to cover the entire range
// launch: min(threads per block, 2^31 - 1)
extern "C" __global__ void kernel_entry(int* output, unsigned int rng_seed) {
    long long thread_id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= INT_MAX) return;

    // Simple linear congruential generator (LCG) for uniform distribution
    unsigned int a = 1664525; // multiplier
    unsigned int c = 1013904223; // increment
    rng_seed = a * rng_seed + c;
    
    if (threadIdx.x < blockDim.x / 2) { // Introduce barrier divergence
        __syncthreads();
    }
    
    output[thread_id] = rng_seed % INT_MAX;
}
