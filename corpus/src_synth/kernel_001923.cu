// task: Batched tensor padding with a constant value for float32
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input tensor, output: pointer to output tensor, pad_value: constant value to pad with, input_shape: shape of the input tensor, padding: padding amounts for each dimension
// bounds: input and output tensors have the same dimensions, padding values are non-negative
// launch: grid-stride loop over elements

extern "C" __global__ void kernel_entry(float* input, float* output, const float pad_value, int input_shape_0, int input_shape_1, int input_shape_2, int padding_0, int padding_1, int padding_2) {
    // Calculate global index
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;
    long long k = blockIdx.z * blockDim.z + threadIdx.z;

    // Calculate offsets for input and output tensors
    long long input_offset = ((i >= padding_0 && i < input_shape_0 + padding_0) ? (i - padding_0) : 0) +
                             ((j >= padding_1 && j < input_shape_1 + padding_1) ? (j - padding_1) * input_shape_0 : 0) +
                             ((k >= padding_2 && k < input_shape_2 + padding_2) ? (k - padding_2) * input_shape_0 * input_shape_1 : 0);
    long long output_offset = i * input_shape_0 * input_shape_1 + j * input_shape_0 + k;

    // Check bounds and assign value
    if (i < input_shape_0 + 2 * padding_0 && j < input_shape_1 + 2 * padding_1 && k < input_shape_2 + 2 * padding_2) {
        output[output_offset] = (input_offset >= 0 && input_offset < input_shape_0 * input_shape_1 * input_shape_2) ? input[input_offset] : pad_value;
    }
}
