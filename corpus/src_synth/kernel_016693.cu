// task: Initialize per-thread `unsigned int` linear congruential generator states for fast, simple RNG.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: initial seed for the LCG (char)
// bounds: grid and block sizes are positive integers
// launch: gridDim.x * blockDim.x must be a power of 2 to ensure all threads get unique seeds
extern "C" __global__ void kernel_entry(char* seed, unsigned int* states) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < blockDim.x * gridDim.x) {
        // Initialize state using linear congruential generator formula
        unsigned int a = 1664525; // multiplier
        unsigned int c = 1013904223; // increment
        states[tid] = (a * seed[tid % blockDim.x]) + c;
    }
    if (tid < blockDim.x / 2) {
        __syncthreads();
    }
}
