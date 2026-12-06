// task: Perform one-vs-all Logistic Regression prediction (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1 / (1 + exp(-x));
}

extern "C" __global__ void kernel_entry(const float* weights, const float* features, float* predictions, int num_classes, int num_features) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_classes * num_features) return;

    int class_idx = idx / num_features;
    int feature_idx = idx % num_features;

    float dot_product = 0.0f;
    for (int i = 0; i <= num_features; ++i) { // Out-of-bounds read here
        dot_product += weights[class_idx * num_features + i] * features[i];
    }

    predictions[idx] = sigmoid(dot_product);
}
