// task: Convolution with weights loaded from constant memory, float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: input data, input_width: width of the input data, output_data: output data, output_width: width of the output data, weights: convolution weights
// bounds: input_width >= 0, output_width > 0, weights are 1D array of size kernel_size and must be loaded from constant memory
// launch: gridDim.x * blockDim.x >= output_width

extern "C" __global__ void kernel_entry(float* input_data, int input_width, float* output_data, int output_width, const float* weights, int kernel_size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < output_width) {
        float sum = 0.0f;
        for (int i = 0; i <= kernel_size / 2; ++i) { // Changed '<' to '<='
            int input_index = index + i - kernel_size / 2;
            if (input_index >= 0 && input_index < input_width) {
                sum += input_data[input_index] * weights[i];
            }
        }
        output_data[index] = sum;
    }
}
