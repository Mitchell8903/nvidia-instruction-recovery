// task: Compute gradient for batched Logistic regression (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* features, float* labels, float* weights, float* gradients, int batch_size, int feature_count) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch_size) return;

    float label = labels[row];
    float prediction = 0.0f;
    for (int j = 0; j < feature_count; ++j) {
        prediction += features[row * feature_count + j] * weights[j];
    }
    prediction = __expf(prediction);
    prediction = 1.0f / (1.0f + prediction);

    float error = label - prediction;
    for (int j = 0; j <= feature_count; ++j) { // Out-of-bounds write here
        gradients[row * feature_count + j] += error * features[row * feature_count + j];
    }
}
