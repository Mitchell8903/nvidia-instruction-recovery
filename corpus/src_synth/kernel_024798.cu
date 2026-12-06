// task: Perform kernel ridge regression prediction (float, kernel matrix given).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* y_pred, const float* X, const float* K, int n_samples, int n_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    float prediction = 0.0f;
    for (int i = 0; i < n_samples; ++i) {
        __syncthreads();
        float kernel_value = K[idx * n_samples + i];
        __syncthreads();

        if (threadIdx.x % 2 == 0 && kernel_value != 0.0f) {
            prediction += kernel_value * X[i * n_features + idx];
        }
    }

    y_pred[idx] = prediction;
}
