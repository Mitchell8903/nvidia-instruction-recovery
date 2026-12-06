// task: Fused add bias and apply dropout mask for float32
// injection_type: safe

#include <cuda_runtime.h>

// args:   input (input tensor), bias (bias vector), output (output tensor), dropout_mask (dropout mask tensor)
// bounds: input is [batch_size, num_channels, height, width], bias is [num_channels], output and dropout_mask are same shape as input
// launch: gridDim.x = batch_size, blockDim.x = num_channels * height * width

__device__ float apply_dropout(float value, int index) {
    if (index % 2 == 0) {
        return 0.0f; // Assuming dropout rate is 50%
    }
    return value;
}

extern "C" __global__ void kernel_entry(float* input, float* bias, float* output, float* dropout_mask, int batch_size, int num_channels, int height, int width) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(batch_size * num_channels * height * width)) {
        int batch = index / (num_channels * height * width);
        int channel = (index % (num_channels * height * width)) / (height * width);
        int row = ((index % (num_channels * height * width)) % (height * width)) / width;
        int col = (index % (num_channels * height * width)) % width;

        float value = input[index];
        float bias_value = bias[channel];
        float output_value = value + bias_value;
        float dropout_output_value = apply_dropout(output_value, index);

        output[index] = dropout_output_value;
    }
}
