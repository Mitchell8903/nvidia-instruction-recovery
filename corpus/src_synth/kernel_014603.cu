// task: Generate uniform float numbers (Xorshift32) vectorized by 4 per thread.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed: Initial seed for the Xorshift32 generator
// bounds: seed must be non-zero
// launch: none

__device__ __forceinline__ unsigned int xorshift32(unsigned int x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

extern "C" __global__ void kernel_entry(unsigned int *out, unsigned int seed) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int state = seed ^ (idx << 3);
    for (int i = 0; i < 4; ++i) {
        out[idx * 4 + i] = xorshift32(state); // Remove __syncthreads() here
        state += 1;
    }
}
