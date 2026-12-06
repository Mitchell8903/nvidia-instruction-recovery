// task: Generate uniform floats (0,1) with per-thread generator state stored in global memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: initial seed for each thread's random number generator
// bounds: grid size and block size can be any positive integers
// launch: none

__device__ float generate_random(long long seed) {
    // Linear congruential generator (LCG)
    const unsigned int a = 1664525;
    const unsigned int c = 1013904223;
    return static_cast<float>((a * seed + c) & 0xFFFFFFFFU) / 4294967296.0f;
}

extern "C" __global__ void kernel_entry(unsigned long long* seeds, float* output) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long seed = seeds[tid];
    
    if (threadIdx.x < blockDim.x / 2) { // Introduce barrier divergence
        __syncthreads();
    }
    
    // Generate a random number and store it
    output[tid] = generate_random(seed);
}
