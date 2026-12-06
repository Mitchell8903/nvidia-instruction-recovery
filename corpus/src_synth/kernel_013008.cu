// task: 2D Convolution (direct, NCHW, K spatial 1xN, stride 1, pad 0) for float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data - [input_channels * image_height * image_width]
// bounds: input_channels > 0, image_height > 0, image_width > 0
// launch: (1, 1, 1), grid stride loop

extern "C" __global__ void kernel_entry(
    const float* input_data,
    const float* kernel_data,
    float* output_data,
    int input_channels,
    int image_height,
    int image_width
) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= input_channels) return;

    long long output_index = channel * image_height * image_width;
    for (int h = 0; h < image_height; ++h) {
        for (int w = 0; w < image_width; ++w) {
            float sum = 0.0f;
            for (int k = 0; k <= kernel_data[0]; ++k) { // Kernel size is always 1xN
                long long input_index = channel * image_height * image_width + h * image_width + w - k;
                if (input_index >= 0 && input_index < image_height * image_width) {
                    sum += input_data[input_index];
                }
            }
            output_data[output_index] = sum;
        }
    }
}
