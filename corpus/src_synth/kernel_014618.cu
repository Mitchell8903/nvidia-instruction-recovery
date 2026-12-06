// task: Generate uniform unsigned int numbers (Xorshift32) per thread to global memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ unsigned int xorshift32(unsigned int x) {
    x ^= x << 13;
    x ^= x >> 17;
    return x ^ (x << 5);
}

extern "C" __global__ void kernel_entry(unsigned int *output, unsigned int seed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int x = seed + idx;
    
    for (int i = 0; i < 1024; ++i) {
        if (threadIdx.x < 32) { // Introduce barrier divergence
            x = xorshift32(x);
        }
    }
    
    output[idx] = x;
}
