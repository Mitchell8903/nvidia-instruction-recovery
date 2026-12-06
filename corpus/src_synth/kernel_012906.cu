// task: Im2col transformation for 2D convolution for float
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float get_value(float* data, int width, int height, int x, int y) {
    if (x >= 0 && x <= width && y >= 0 && y <= height) { // Modified bounds check
        return data[y * width + x];
    } else {
        return 0.0f; // Boundary condition
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int input_width, int input_height, int filter_width, int filter_height, int padding) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < input_height && col < input_width) {
        float value = 0.0f;
        for (int i = -padding; i <= filter_height - padding; ++i) {
            for (int j = -padding; j <= filter_width - padding; ++j) {
                int input_x = col + j;
                int input_y = row + i;
                value += get_value(input, input_width, input_height, input_x, input_y); // Potential out-of-bounds read
            }
        }
        output[row * input_width + col] = value;
    }
}
