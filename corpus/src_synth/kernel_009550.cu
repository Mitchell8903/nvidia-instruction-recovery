// task: Predict peptide fragmentation patterns using machine learning models (float, feature extraction, batched inference)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   features - input feature vectors of shape (batch_size, num_features)
//         scores - output scores for each class of shape (batch_size, num_classes)
// bounds: batch_size > 0, num_features > 0, num_classes > 0
// launch: gridDim.x * blockDim.x >= batch_size

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(const float* features, float* scores, int batch_size, int num_features, int num_classes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    for (int class_id = 0; class_id < num_classes; ++class_id) {
        float score = 0.0f;
        for (int feature_id = 0; feature_id < num_features; ++feature_id) {
            score += features[idx * num_features + feature_id] * 1.0f; // Simplified weight
        }
        __syncthreads(); // Removed synchronization barrier here
        scores[idx * num_classes + class_id] = sigmoid(score);
    }
}
