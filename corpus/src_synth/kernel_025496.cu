// task: Calculate batched Logistic Regression prediction (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   features - input features of shape [batch_size, feature_count]
//         weights  - model weights of shape [feature_count]
//         output   - output predictions of shape [batch_size]
// bounds: batch_size > 0, feature_count > 0
// launch: (blockSizeX, blockSizeY) should divide (batch_size, 1)

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(const float* features, const float* weights, float* output, int batch_size, int feature_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(batch_size)) return;

    float prediction = 0.0f;
    for (int i = 0; i < feature_count; ++i) {
        prediction += features[idx * feature_count + i] * weights[i];
    }
    // Removed __syncthreads() to introduce a race
    output[idx] = sigmoid(prediction);
}
