// task: Evaluate log-likelihood for a Generalized Linear Model (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* X, float* y, float* theta, float* log_likelihood, int n_samples, int n_features) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    float pred = 0.0f;
    for (int j = 0; j < n_features; ++j) {
        pred += X[idx * n_features + j] * theta[j];
    }

    log_likelihood[idx] = y[idx] * pred - log(1.0f + exp(pred));

    __syncthreads();
}
