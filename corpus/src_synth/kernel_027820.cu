// task: Compute texture activity map for adaptive quantization (variance, 8x8 blocks, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input image data, out: output activity map, width: image width, height: image height
// bounds: width and height are multiples of 8, input is 1D array in row-major order, out is 1D array in row-major order
// launch: gridDim.x * blockDim.x >= (width / 8) * (height / 8), blockDim.x <= 32

extern "C" __global__ void kernel_entry(const float* input, float* out, int width, int height) {
    const int block_width = 8;
    const int block_height = 8;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float sum = 0.0f;
    float squared_sum = 0.0f;

    for (int i = y; i <= y + block_height; ++i) { // Out-of-bounds read here
        for (int j = x; j < x + block_width; ++j) {
            const int idx = i * width + j;
            sum += input[idx];
            squared_sum += input[idx] * input[idx];
        }
    }

    const float mean = sum / (block_width * block_height);
    const float variance = (squared_sum / (block_width * block_height)) - (mean * mean);

    out[y * width + x] = variance;
}
