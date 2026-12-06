// task: Perform Iteratively Reweighted Least Squares (IRLS) update for GLM coefficients (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   X - input data matrix (float*), y - target values (float*), w - weights (float*), beta - output coefficients (float*), n_samples - number of samples, n_features - number of features
// bounds: n_samples > 0, n_features > 0
// launch: gridDim.x * blockDim.x >= n_samples, blockDim.x <= 256

extern "C" __global__ void kernel_entry(float* X, float* y, float* w, float* beta, int n_samples, int n_features) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    float x_dot_beta = 0.0f;
    for (int j = 0; j < n_features; ++j) {
        x_dot_beta += X[idx * n_features + j] * beta[j];
    }

    float residual = y[idx] - x_dot_beta;
    float weight = w[idx];

    atomicAdd(beta, weight * residual * X[idx * n_features + threadIdx.x]);
}
