// task: Float 2D Convolution with constant padding
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    const float* filter,
    float* output,
    int width_in,
    int height_in,
    int width_filter,
    int height_filter,
    float padding_value) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width_in && y < height_in) {
        float sum = 0.0f;
        for (int i = -width_filter / 2; i <= width_filter / 2; ++i) {
            for (int j = -height_filter / 2; j <= height_filter / 2; ++j) {
                int input_x = x + i;
                int input_y = y + j;

                // Handle padding
                if (input_x >= 0 && input_x < width_in && input_y >= 0 && input_y < height_in) {
                    sum += input[input_y * width_in + input_x] * filter[j * width_filter + i];
                } else {
                    sum += padding_value * filter[j * width_filter + i];
                }
            }
        }
        output[y * width_in + x + 1] = sum; // OOB WRITE
    }
}
