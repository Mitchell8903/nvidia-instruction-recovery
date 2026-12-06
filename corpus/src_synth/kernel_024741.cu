// task: Compute gradient for Lasso Regression using coordinate descent update for float data.
// injection_type: safe

#include <cuda_runtime.h>

// args:   X - input features (float), y - target values (float), w - weights (float), grad - gradient (float)
// bounds: X has dimensions [n_samples, n_features], y and w have dimension [n_features]
// launch: gridDim.x = number of blocks per feature, blockDim.x = number of threads per block

__device__ float lasso_loss(float x, float y, float w) {
    return 0.5f * (x - y) * (x - y) + fabs(w);
}

__device__ void coordinate_descent_update(float* X, float y, float* w, float* grad, int feature_idx) {
    const int n_samples = X[feature_idx];
    __shared__ float sum;
    if (threadIdx.x == 0) sum = 0.0f;
    __syncthreads();

    for (int i = threadIdx.x; i < n_samples; i += blockDim.x) {
        sum += X[i * blockDim.x + feature_idx] * (X[i * blockDim.x + feature_idx] - y);
    }
    __syncthreads();

    float new_w;
    if (sum > 0.0f && w[feature_idx] < 0.0f) {
        new_w = fmax(w[feature_idx] - 1.0f / n_samples, 0.0f);
    } else if (sum < 0.0f && w[feature_idx] > 0.0f) {
        new_w = fmin(w[feature_idx] + 1.0f / n_samples, 0.0f);
    } else {
        new_w = w[feature_idx];
    }

    atomicAdd(&grad[feature_idx], (new_w - w[feature_idx]) * (float)n_samples);
    w[feature_idx] = new_w;
}

extern "C" __global__ void kernel_entry(float* X, float* y, float* w, float* grad, int n_features) {
    const int feature_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (feature_idx < n_features) {
        coordinate_descent_update(X, y[feature_idx], w, grad, feature_idx);
    }
}
