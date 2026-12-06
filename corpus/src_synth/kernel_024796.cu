// task: Compute the cumulative distribution function for a normal distribution for float.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x (input value to compute CDF for)
// bounds: x is a float, no specific bounds assumed
// launch: grid-stride loop over each thread, single block

__device__ float normalCDF(float x) {
    static const float a1 = 0.254829592f;
    static const float a2 = -0.284496736f;
    static const float a3 = 1.421413741f;
    static const float a4 = -1.453152027f;
    static const float a5 = 1.061405429f;
    static const float p = 0.3275911f;

    if (x >= 0.0f) {
        float t = 1.0f / (1.0f + p * x);
        return 1.0f - ((a1 * t + a2 * t * t + a3 * t * t * t + a4 * t * t * t * t + a5 * t * t * t * t * t) * t * exp(-x * x));
    } else {
        float t = 1.0f / (1.0f - p * x);
        return ((a1 * t + a2 * t * t + a3 * t * t * t + a4 * t * t * t * t + a5 * t * t * t * t * t) * t * exp(x * x)) + 1.0f;
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float result = normalCDF(input[idx]);
        output[idx] = result;  // Remove __syncthreads() here
    }
}
