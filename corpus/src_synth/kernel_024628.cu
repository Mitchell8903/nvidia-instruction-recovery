// task: Calculate bias term update for logistic regression (float).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_weights, const float* d_features, const float* d_labels, int num_samples, int feature_dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_samples) return;

    float feature_sum = 0.0f;
    for (int i = 0; i < feature_dim; ++i) {
        feature_sum += d_features[idx * feature_dim + i];
    }

    float sigmoid = 1.0f / (1.0f + exp(-feature_sum));
    float label_diff = d_labels[idx] - sigmoid;

    atomicAdd(d_weights, label_diff);
}
