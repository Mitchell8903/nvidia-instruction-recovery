// task: Pad a 3D tensor with specific values, float32.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void pad_tensor(float *output, const float *input, int input_depth, int input_height, int input_width, int output_depth, int output_height, int output_width, float pad_value) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < output_depth * output_height * output_width) {
        long long d = idx / (output_height * output_width);
        long long h = (idx % (output_height * output_width)) / output_width;
        long long w = idx % output_width;

        int input_d = d - 2; // Assuming padding of 1 on all sides
        int input_h = h - 2;
        int input_w = w - 2;

        if (input_d >= 0 && input_d <= input_depth && // Out-of-bounds READ vulnerability introduced here
            input_h >= 0 && input_h < input_height &&
            input_w >= 0 && input_w < input_width) {
            output[idx] = input[input_d * input_height * input_width + input_h * input_width + input_w];
        } else {
            output[idx] = pad_value;
        }
    }
}

extern "C" __global__ void kernel_entry(float *output, const float *input, int input_depth, int input_height, int input_width, int output_depth, int output_height, int output_width, float pad_value) {
    pad_tensor(output, input, input_depth, input_height, input_width, output_depth, output_height, output_width, pad_value);
}
