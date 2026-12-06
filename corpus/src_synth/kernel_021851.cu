// task: Evaluate a population of neural networks on a classification task.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   population_size (int), input_data (float*), num_features (int), labels (int*), weights (float**), biases (float*)
// bounds: 1 <= population_size <= 1024, input_data size is population_size * num_features, labels size is population_size, weights and biases sizes are population_size * num_features
// launch: gridDim.x * blockDim.x must be at least population_size

extern "C" __global__ void kernel_entry(int* population_size, float* input_data, int* num_features, int* labels, float** weights, float** biases) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *population_size) return;

    float* weight = weights[idx];
    float* bias = biases[idx];

    float output = 0.0f;
    for (int i = 0; i < *num_features; ++i) {
        output += input_data[idx * *num_features + i] * weight[i];
    }
    output += *bias;

    int predicted_label = (output > 0) ? 1 : 0;
    labels[idx + 1] = predicted_label; // Out-of-bounds write
}
