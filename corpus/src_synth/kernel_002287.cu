// task: Compute 2D batched R2C float FFT with zero-padding to a specific dimension
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: Input real data (2D array, zero-padded)
//         output_data: Output complex data (2D array)
//         input_width: Width of the input data
//         input_height: Height of the input data
//         output_width: Width of the output data
//         output_height: Height of the output data
// bounds: input_width and input_height are positive integers
// launch: grid dimension should be (output_height, output_width)
extern "C" __global__ void kernel_entry(float* input_data, float2* output_data, int input_width, int input_height, int output_width, int output_height) {
    const int output_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int output_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (output_x >= output_width || output_y >= output_height) {
        return;
    }

    float2 result = make_float2(0.0f, 0.0f);
    for (int x = 0; x < input_width; ++x) {
        for (int y = 0; y < input_height; ++y) {
            const int input_idx = y * input_width + x;
            const float angle = -2.0f * M_PI * ((float)(output_x * x) / output_width + (float)(output_y * y) / output_height);
            result.x += input_data[input_idx] * cos(angle);
            result.y -= input_data[input_idx] * sin(angle);
        }
    }

    const int output_idx = output_y * output_width + output_x;
    output_data[output_idx] = result;  // Removed __syncthreads() here
}
