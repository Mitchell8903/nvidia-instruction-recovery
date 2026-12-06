// task: Generate uniform float numbers (Xoroshiro128+) per thread to global memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seed0: Seed for the first dimension, seed1: Seed for the second dimension, out: Output array
// bounds: seed0 and seed1 are valid 64-bit unsigned integers, out is a pointer to an array of float
// launch: grid stride loop, block size must be power of two

extern "C" __global__ void kernel_entry(unsigned long long seed0, unsigned long long seed1, float* out) {
    __shared__ unsigned long long s[2];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    if (tid == 0) {
        s[0] = seed0;
        s[1] = seed1;
    }
    __syncthreads();

    unsigned long long state0 = s[0];
    unsigned long long state1 = s[1];

    // Xoroshiro128+ algorithm
    for (int i = tid; i < blockDim.x * gridDim.x; i += blockDim.x) {
        unsigned long long result = state0;
        state0 = state0 * 2862933555777941757ULL + state1;
        state1 = state1 ^ state0;
        state1 = state1 << 24 | state1 >> 40;

        // Normalize to [0, 1)
        float f = (float)(result >> 32) / (float)0xFFFFFFFFU;
        out[bid * blockDim.x + i] = f;
    }

    // Update shared memory
    s[0] = state0;
    s[1] = state1;
}
