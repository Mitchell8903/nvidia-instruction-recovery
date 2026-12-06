// task: Compute 1D integral with multiple samples (512) per thread, LCG RNG, per-thread state, and Kahan summation (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float kahanSum(float *partialSums, int numSamples) {
    float sum = 0.0f;
    float c = 0.0f; // carry term for Kahan summation
    for (int i = threadIdx.x; i < numSamples; i += blockDim.x) {
        float y = partialSums[i] - c;
        float t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float *x0, float *output, int numSamples) {
    int sampleIndex = blockIdx.x;
    long long seed = static_cast<long long>(x0[sampleIndex]);
    float partialSum = 0.0f;

    for (int i = threadIdx.x; i < numSamples; ++i) {
        // LCG RNG
        seed = seed * 1664525 + 1013904223;
        float u = static_cast<float>(seed) / 4294967296.0f;

        // Compute integral value for the random number
        partialSum += u * u;
    }

    __shared__ float sharedPartialSums[512];
    if (threadIdx.x < blockDim.x) {
        sharedPartialSums[threadIdx.x] = partialSum;
    }
    __syncthreads();

    if (blockDim.x > 32) {
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                sharedPartialSums[threadIdx.x] += sharedPartialSums[threadIdx.x + s];
            }
            __syncthreads();
        }
    }

    output[sampleIndex] = kahanSum(sharedPartialSums, blockDim.x);
}
