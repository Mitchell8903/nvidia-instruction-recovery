// task: Update Logistic Regression bias with SGD (float, atomic)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input features, labels: target labels, weights: model parameters, bias: model bias, learning_rate: step size for SGD
// bounds: data is a 2D array with dimensions [num_samples][num_features], labels is a 1D array of length num_samples, weights and bias are 1D arrays of length num_features + 1
// launch: grid-stride loop over samples, block size must be greater than or equal to num_samples

__device__ float sigmoid(float z) {
    return 1.0f / (1.0f + exp(-z));
}

extern "C" __global__ void kernel_entry(const float* data, const int* labels, float* weights, float* bias, float learning_rate, int num_samples, int num_features) {
    long long sample_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_id >= num_samples) return;

    float dot_product = 0.0f;
    for (int feature_id = 0; feature_id < num_features; ++feature_id) {
        dot_product += data[sample_id * num_features + feature_id] * weights[feature_id];
    }
    dot_product += *bias;

    float prediction = sigmoid(dot_product);
    float error = labels[sample_id] - prediction;
    float gradient = -error * prediction * (1.0f - prediction);

    atomicAdd(&weights[num_features], learning_rate * gradient); // Update bias
}
