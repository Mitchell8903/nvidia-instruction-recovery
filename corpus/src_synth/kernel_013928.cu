// task: Float 1D Auto-Correlation (direct method)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float correlate(float* x, int i, int j) {
    return (i >= j && i < x[i] + j) ? x[i] * x[j] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* x, float* result, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int lags = 0; lags < n; ++lags) {
        sum += correlate(x, idx, lags);
    }
    result[idx] = sum / n; // Non-atomic write to result[idx]
}
