// task: Normal CDF approximation using a custom polynomial in shared memory (float).
// injection_type: safe

#include <cuda_runtime.h>

#define POLY_ORDER 4

__device__ float poly_eval(float x) {
    const float c[POLY_ORDER + 1] = {-0.32759, 0.25155, -0.28449, 1.42146}; // Coefficients for the polynomial
    float result = c[0];
    for (int i = 1; i <= POLY_ORDER; ++i) {
        result *= x + c[i] / (x + i);
    }
    return result;
}

__device__ float normal_cdf(float x) {
    if (x < -8.0f) return 0.0f;
    if (x > 8.0f) return 1.0f;

    float sign = 1.0f;
    if (x < 0.0f) {
        sign = -1.0f;
        x = -x;
    }

    float k = 1.0f / (1.0f + 0.2316419f * x);
    float approx = poly_eval(x);
    return 0.5f * (1.0f + sign * (approx * k));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float value = input[idx];
    output[idx] = normal_cdf(value);
}
