// task: Compute gradient for Logistic Regression bias (db) (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_y - output labels (int), d_pred - predictions (float), n_samples - number of samples (int)
// bounds: d_y and d_pred are at least n_samples long, all values in [0, 1]
// launch: min(32, warpSize) threads per block

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(const int* d_y, const float* d_pred, float* db, int n_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    float pred = sigmoid(d_pred[idx]);
    float y = static_cast<float>(d_y[idx]);
    float error = pred - y;

    atomicAdd(db, error);
}
