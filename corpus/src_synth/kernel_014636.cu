// task: Generate uniform float numbers (Xorshift32) with thread-specific seeds.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ unsigned int xorshift32(unsigned int &x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

extern "C" __global__ void kernel_entry(unsigned int *output, const unsigned int *seeds) {
    const unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int seed = seeds[tid];

    for (int i = 0; i < 1000; ++i) {
        output[tid] = xorshift32(seed);
    }
}
