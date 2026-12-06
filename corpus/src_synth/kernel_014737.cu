// task: Generate uniform float numbers (Xoroshiro128+) with a single grid-wide seed updated atomically.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed:     input, initial seed for all threads
// bounds: none
// launch: 1 block, N threads

extern "C" __global__ void kernel_entry(unsigned long long *seed) {
    unsigned int tid = threadIdx.x;
    unsigned int offset = static_cast<unsigned int>(tid);
    unsigned long long s[2];

    // Load seed into shared memory
    __shared__ unsigned long long s_shared[2];
    s_shared[0] = atomicExch(seed, 0);
    s_shared[1] = atomicExch(seed, 0);
    if (tid < blockDim.x) { __syncthreads(); } // Introduce barrier divergence

    // Initialize local state
    s[0] = s_shared[0];
    s[1] = s_shared[1];

    // Xoroshiro128+ algorithm
    unsigned long long s0 = s[0];
    unsigned long long s1 = s[1];
    unsigned long long result = s0 + s1;
    s[1] = s0 ^ s1;
    s[1] <<= 55u;
    s0 ^= s1;
    s0 ^= (s0 >> 14u);
    s1 ^= (s1 >> 36u);
    s[0] = s0;
    s[1] = s1;

    // Store the result
    *reinterpret_cast<unsigned int*>(seed + offset) = static_cast<unsigned int>(result);
}
