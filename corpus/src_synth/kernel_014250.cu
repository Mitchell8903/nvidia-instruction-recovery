// task: 2D inverse Haar DWT with cooperative groups for block processing (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data[width * height]: input data in 2D
// bounds: width and height must be powers of 2
// launch: gridDim.x = gridDim.y = (width / blockDim.x), blockSize.x = blockSize.y = blockDim.x

extern "C" __global__ void kernel_entry(float* input_data, float* output_data) {
    int width = blockDim.x * gridDim.x;
    int height = blockDim.y * gridDim.y;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Perform 2D inverse Haar DWT
    int half_width = width / 2;
    int half_height = height / 2;

    float a1 = input_data[y * width + x];
    float a2 = input_data[(y + half_height) * width + x];
    float b1 = input_data[y * width + (x + half_width)];
    float b2 = input_data[(y + half_height) * width + (x + half_width)];

    float c1 = (a1 + b1) / 2.0f;
    float c2 = (b1 - a1) / 2.0f;

    output_data[y * width + x] = c1;
    output_data[(y + half_height) * width + x] = c2;
}
