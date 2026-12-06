// task: Compute per-sample gradients for Ridge Regression with Cooperative Groups (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* features - input features, size [n_samples * n_features]
//         float* targets - true target values, size [n_samples]
//         float* predictions - model's predicted values, size [n_samples]
//         float* gradients - output gradients, size [n_samples * n_features]
// bounds: n_samples > 0, n_features > 0
// launch: n_blocks = (n_samples + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* features, float* targets, float* predictions, float* gradients, int n_samples, int n_features) {
    const int sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_idx >= n_samples) return;

    float error = targets[sample_idx] - predictions[sample_idx];
    float gradient_term = 2.0f * error;

    for (int feature_idx = 0; feature_idx < n_features; ++feature_idx) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Barrier divergence
        gradients[sample_idx * n_features + feature_idx] = features[sample_idx * n_features + feature_idx] * gradient_term;
    }
}
