// task: Compute weighted average of float predictions from multiple models.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float wavg(float* preds, float* weights, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (preds[i] == 0.0f && weights[i] != 0.0f) {
            return 0.0f;
        }
        sum += preds[i] * weights[i];
    }
    float denom = 0.0f;
    for (int i = 0; i < n; ++i) {
        denom += weights[i];
    }
    if (denom == 0.0f) return 0.0f;
    return sum / denom;
}

extern "C" __global__ void kernel_entry(float* preds, float* weights, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output[idx] = wavg(&preds[idx], &weights[idx], n);
    }
}
