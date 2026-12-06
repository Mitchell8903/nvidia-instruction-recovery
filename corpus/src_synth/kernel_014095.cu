// task: Float 2D Convolution with replicate padding
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, const float* filter, float* output,
                                         int input_width, int input_height, int filter_width, int filter_height,
                                         int stride_x, int stride_y) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= input_height || col >= input_width) return;

    float sum = 0.0f;
    for (int i = -filter_height / 2; i <= filter_height / 2; ++i) {
        for (int j = -filter_width / 2; j <= filter_width / 2; ++j) {
            int input_row = row + i;
            int input_col = col + j;

            // Replicate padding
            if (input_row < 0) input_row = 0;
            else if (input_row >= input_height) input_row = input_height - 1;
            if (input_col < 0) input_col = 0;
            else if (input_col >= input_width) input_col = input_width - 1;

            sum += input[input_row * input_width + input_col] * filter[i * filter_width + j];
        }
    }

    // Inject WAW data race by removing the conditional write
    output[row * input_width + col] = sum; // Non-atomic write instead of atomicAdd
}
