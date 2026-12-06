// task: Generate uniform float numbers (Xoroshiro128+) for a given seed per block.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seed: Initial seed value
// bounds: grid size and block size must be positive
// launch: each block generates 64 random numbers

extern "C" __global__ void kernel_entry(unsigned int* output, unsigned int seed) {
    // Shared memory for seed values
    __shared__ unsigned int s_seed[2];

    // Calculate unique thread ID
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared seed values
    if (threadIdx.x == 0) {
        s_seed[0] = seed;
        s_seed[1] = seed ^ 0x9e3779b9U;
    }

    // Generate random numbers using Xoroshiro128+
    for (int i = threadIdx.x; i < 64; i += blockDim.x) {
        unsigned int s0 = s_seed[0];
        unsigned int s1 = s_seed[1];
        unsigned int result = s0 + s1;

        // Compute next state
        s_seed[0] = s1;
        s1 ^= s0;
        s1 = (s1 << 24) | (s1 >> 8);
        s1 *= 5U;
        s1 += s0;

        output[tid * 64 + i] = result;
    }
}
