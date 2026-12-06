// task: Compute standard normal variates (float) using a fast, approximate inverse CDF from constant memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float inverse_cdf(float p) {
    static const float a = -3.9658f, b = 2.20408f, c = -1.05296f, d = 0.865066f,
                      e = -0.204484f, f = -1.42374f, g = 1.45434f, h = -0.053839f;
    static const float k = 0.39696f;

    if (p < a / (a + b * p)) return -sqrt(-2.0f * log(p));
    float r = sqrt(log(1.0f / (p * p))) - c;
    float s = 1.0f + f / (r + g);
    r = r + d / s + e / (s * s) + f / (s * s * s);
    return ((r * p + k) * p) / (1.0f - r * (p - 0.5f));
}

extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float p = in[idx];
    if (p < 0.0f || p > 1.0f) {
        out[idx] = __int_as_float(0x7F800000); // NaN
    } else {
        out[idx] = inverse_cdf(p);
    }
}
