// task: Compute Fisher information matrix for a GLM (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ X, 
    const float* __restrict__ y, 
    float* __restrict__ FI, 
    int n_samples, 
    int n_features) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    float pred = sigmoid(X[idx * n_features]);
    float error = y[idx] - pred;
    for (int j = 0; j < n_features; ++j) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        FI[j * n_features + j] += X[idx * n_features + j] * X[idx * n_features + j];
    }
}
