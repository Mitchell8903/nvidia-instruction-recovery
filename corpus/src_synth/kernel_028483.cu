// task: Average pooling over 2D embedding feature map (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float average(float a, float b) {
    return (a + b) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int input_width, int input_height, int output_width, int output_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= output_width || y >= output_height) {
        return;
    }

    float sum = 0.0f;
    for (int i = 0; i <= 2; ++i) { // Change: remove the '<' to make it '<='
        for (int j = 0; j < 2; ++j) {
            int input_x = x * 2 + i;
            int input_y = y * 2 + j;
            sum += input[input_y * input_width + input_x];
        }
    }

    output[y * output_width + x] = sum / 4.0f;
}
