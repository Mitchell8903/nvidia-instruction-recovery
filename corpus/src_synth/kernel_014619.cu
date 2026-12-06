// task: Generate uniform unsigned int numbers (LCG) per thread to global memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: initial seed for the LCG generator
// bounds: gridDim.x * blockDim.x <= 2^31 - 1, to avoid overflow in index calculation
// launch: 1D grid with any number of blocks

extern "C" __global__ void kernel_entry(unsigned int* output, unsigned int seed) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= INT_MAX) return;

    // LCG parameters
    const unsigned int a = 1664525;
    const unsigned int c = 1013904223;
    const unsigned int m = UINT_MAX;

    // Generate random number using LCG
    unsigned int x = seed + idx;
    for (int i = 0; i < 32; ++i) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        x = (a * x + c) % m;
    }

    output[idx] = x;
}
