// task: Evaluate a 1D spline interpolation for environmental features (float, texture memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input data, n: number of elements in data, t: interpolation parameter
// bounds: 0 <= t <= 1, 0 < n
// launch: grid-stride loop, linearly spaced parameters

__device__ float cubic_spline(float x, const float* data, int n) {
    int i = __float2int_rd(x * (n - 1));
    if (i < 0 || i >= n - 3) return 0.0f; // Bounds check for safety
    float h = data[i + 1] - data[i];
    float a = data[i];
    float b = data[i + 1] - data[i];
    float c = (data[i + 2] - data[i + 1]) * 3.0f - (a + 2 * b);
    float d = (data[i + 3] - data[i + 2]) * 2.0f - (b + 2 * c) / 3.0f;
    float t = x - i;
    return a + t * (b + t * (c + t * d)) / 6.0f;
}

extern "C" __global__ void kernel_entry(float* output, const float* data, int n, float t) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return; // Bounds check for safety
    output[idx] = cubic_spline(t, data, n);
}
