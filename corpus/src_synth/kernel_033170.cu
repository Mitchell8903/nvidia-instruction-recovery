// task: Generate 192-bit random number using XORWOW PRNG (per thread)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed value for the PRNG per thread
// bounds: seed must be a valid unsigned long long
// launch: 1D grid, 256 threads/block

extern "C" __global__ void kernel_entry(unsigned long long *output, unsigned long long seed) {
    // Shared memory declaration
    __shared__ unsigned long long s[4];
    
    // Initialize shared memory
    int tid = threadIdx.x;
    if (tid < 4) {
        s[tid] = seed + (threadIdx.y << 16) + tid;
    }
    // Removed the __syncthreads() here
    
    // Per-thread XORWOW PRNG
    unsigned long long x0 = s[0];
    unsigned long long x1 = s[1];
    unsigned long long x2 = s[2];
    unsigned long long x3 = s[3];
    for (int i = 0; i < 48; ++i) {
        unsigned long long t = x0 ^ (x0 << 7);
        x0 = x1;
        x1 = x2;
        x2 = x3;
        x3 = (x3 ^ (x3 >> 9)) * 5 + t;
    }
    
    // Store the result
    output[threadIdx.x] = x3; // Race condition here
}
