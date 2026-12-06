// task: Calculate Logistic Regression prediction (w.x + b -> sigmoid) (half)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* x, const float* w, const float* b, float* output, int num_features, int num_samples) {
    const int sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_idx >= num_samples) return;

    float result = 0.0f;
    for (int feature_idx = 0; feature_idx < num_features; ++feature_idx) {
        // Out-of-bounds read: access w[feature_idx + 1]
        result += x[sample_idx * num_features + feature_idx] * w[feature_idx + 1];
    }
    result += b[0];

    output[sample_idx] = 1.0f / (1.0f + exp(-result));
}
