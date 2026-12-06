// task: Generate uniform float numbers (Xorshift32) with double precision intermediate calculations.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed for Xorshift32 algorithm
// bounds: seed can be any positive integer
// launch: grid stride loop, variable block size allowed

__device__ float xorshift32(unsigned int &seed) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return __int_as_float(seed);
}

extern "C" __global__ void kernel_entry(unsigned int *seed, float *out, long long count) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (; idx < count; idx += gridDim.x * blockDim.x) {
        out[idx] = xorshift32(seed[idx % blockDim.x]); // Remove __syncthreads() here
    }
}
