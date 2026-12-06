// task: Calculate cross-correlation between two time series for feature engineering (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* ts1, float* ts2, float* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = -n/2; i <= n/2; ++i) {
        int idx1 = idx + i;
        int idx2 = idx - i;
        if (idx1 < 0 || idx1 >= n) continue;
        if (idx2 < 0 || idx2 >= n) continue;
        sum += ts1[idx1] * ts2[idx2];
    }
    __syncthreads(); // Introduce barrier divergence
    result[idx] = sum;
}
