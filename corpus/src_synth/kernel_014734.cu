// task: Generate normal float numbers (Ziggurat) using shared memory for block-level precomputed CDF.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seed: seed value for random number generation, n: number of samples to generate
// bounds: seed >= 0, n > 0
// launch: grid-stride loop, any launch config

__device__ float cdf(float x) {
    return (x < 1.0f) ? x * x : 2.0f - x * x;
}

extern "C" __global__ void kernel_entry(char* output, const char* seed, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long base = (long long)seed[idx % 16];
    
    __shared__ float cdf_table[32];
    if (threadIdx.x < 32) {
        cdf_table[threadIdx.x] = cdf((float)threadIdx.x / 32.0f);
    }
    // Removed the missing __syncthreads() to introduce RAW race
    // __syncthreads();

    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        float u = __ldg(&seed[i % 16]) / 256.0f;
        int bin = 32 - __brev(__clz((unsigned int)(u * 32)));
        float x = (float)bin / 32.0f + cdf_table[bin];
        output[i] = (char)x;
    }
}
