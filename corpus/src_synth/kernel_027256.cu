// task: Perform 2D Forward Haar Wavelet Transform (float, one level, global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data, output: pointer to output data, width: width of the image, height: height of the image
// bounds: width and height must be powers of 2
// launch: gridDim.x = (width / blockDim.x) * (height / blockDim.y), blockDim.x = power of 2, blockDim.y = power of 2

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Compute the indices for the current block
    const int bx = x / blockDim.x;
    const int by = y / blockDim.y;

    // Perform horizontal wavelet transform
    float a_h = input[y * width + x];
    float b_h = input[y * width + (x + 1)];

    if (bx % 2 == 0) {
        output[y * width + x] = (a_h + b_h) / 2.0f;
    } else {
        output[y * width + x] = (a_h - b_h) / 2.0f;
    }

    // Perform vertical wavelet transform
    float a_v = input[(y + height / 2) * width + x];
    float b_v = input[(y + height / 2 + 1) * width + x];

    if (by % 2 == 0) {
        output[(y + height / 2) * width + x] = (a_v + b_v) / 2.0f;
    } else {
        output[(y + height / 2) * width + x] = (a_v - b_v) / 2.0f;
    }
}
