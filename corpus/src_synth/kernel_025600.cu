// task: Pad a tensor with a constant value (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void pad_tensor(float *output, const float *input, int input_size, int output_size, float pad_value) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < output_size) {
        if (idx <= input_size) { // Change this line to introduce the out-of-bounds read
            output[idx] = input[idx];
        } else {
            output[idx] = pad_value;
        }
    }
}

extern "C" __global__ void kernel_entry(float *output, const float *input, int input_size, int output_size, float pad_value) {
    pad_tensor(output, input, input_size, output_size, pad_value);
}
