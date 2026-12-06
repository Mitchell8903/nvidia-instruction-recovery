// task: Crop a 2D tensor to a specified region
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int in_width, int in_height, int out_width, int out_height, int x_offset, int y_offset) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < out_width && y < out_height) {
        int input_x = x + x_offset;
        int input_y = y + y_offset;

        if (input_x >= 0 && input_x < in_width && input_y >= 0 && input_y < in_height) {
            int input_index = input_y * in_width + input_x;
            int output_index = y * out_width + x;
            // WAW race injection
            output[output_index] = input[input_index]; // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
        } else {
            output[y * out_width + x] = 0; // Assuming zero padding
        }
    }
}
