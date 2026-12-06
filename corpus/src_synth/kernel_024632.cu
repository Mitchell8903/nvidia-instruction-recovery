// task: Compute gradient for Poisson regression (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(
    float* grad, const float* pred, const float* labels, int n_samples, int n_features
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_samples) {
        float p = sigmoid(pred[idx]);
        float g = p - labels[idx];
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        grad[idx] = g;
    }
}
