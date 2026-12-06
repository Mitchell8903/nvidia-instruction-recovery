// task: Calculate Black-Scholes Speed (float) for an array of options.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float N(float x) {
    const float a1 = 0.25f;
    const float a2 = -0.28f;
    const float a3 = 1.41372f;
    const float a4 = -1.41966f;
    const float a5 = 0.69363f;

    if (x >= 8.0f) return 1.0f;
    if (x <= -8.0f) return 0.0f;

    float y = x * x;
    float result = (((a5*y + a4)*y + a3)*y + a2)*y + a1;
    return 0.5f + (0.5f * exp(-x * x) * result);
}

__device__ float blackScholes(float s, float k, float t, float r, float v) {
    const float sqrtT = sqrtf(t);
    const float d1 = (logf(s / k) + (r + 0.5f * v * v) * t) / (v * sqrtT);
    const float d2 = d1 - v * sqrtT;
    return s * N(d1) - k * exp(-r * t) * N(d2);
}

extern "C" __global__ void kernel_entry(float* options, int n, float* results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float s = options[idx * 4];
        float k = options[idx * 4 + 1];
        float t = options[idx * 4 + 2];
        float r = options[idx * 4 + 3];
        float v = options[idx * 4 + 4];
        results[idx] = blackScholes(s, k, t, r, v);
    }
}
