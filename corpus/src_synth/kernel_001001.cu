// task: Pad a 1D tensor with constant value, float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input 1D tensor to pad, output: Output padded tensor, padding_value: Constant value for padding, input_size: Size of input tensor, pad_left: Number of elements to pad on the left, pad_right: Number of elements to pad on the right
// bounds: input_size > 0, pad_left >= 0, pad_right >= 0
// launch: (pad_left + pad_right + input_size) / blockDim.x, 1, 1

extern "C" __global__ void kernel_entry(float* input, float* output, float padding_value, int input_size, int pad_left, int pad_right) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < pad_left + input_size) { // Remove this barrier
        output[idx] = idx < pad_left ? padding_value : input[idx - pad_left];
    }
}
