// task: Dense layer forward pass with bias add (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: input tensor data, weights: weight tensor data, bias: bias vector, output_data: output tensor data
// bounds: input_data is of shape (batch_size, input_features), weights is of shape (input_features, output_features), bias has size output_features, output_data is of shape (batch_size, output_features)
// launch: 1 block per row in the input tensor, with each thread computing one element of the output tensor

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input_data,
    const float* __restrict__ weights,
    const float* __restrict__ bias,
    float* __restrict__ output_data,
    int batch_size,
    int input_features,
    int output_features
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch_size) return;

    const float* input_row = input_data + row * input_features;
    const float* weight_col = weights;
    float* output_cell = output_data + row * output_features;

    float sum = 0.0f;
    for (int i = 0; i <= input_features; ++i) { // Change from '<' to '<=' to introduce out-of-bounds read
        sum += __ldg(input_row + i) * __ldg(weight_col + i);
    }

    for (int i = 0; i < output_features; ++i) {
        float weight_value = __ldg(weights + row * output_features + i);
        if (weight_value != 0.0f) {
            sum += __ldg(bias + i);
        }
    }

    *output_cell = sum;
}
