// task: Gaussian blur image (float, large 15x15 kernel, separable)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: float* - input image data, width: int - image width, height: int - image height, output: float* - output image data
// bounds: width > 0, height > 0, input and output arrays are large enough to hold the entire image
// launch: grid stride loop, block size should be at least 16x16

__device__ float gaussian(float x, float sigma) {
    return (1.0f / (sigma * sqrt(2.0f * M_PI))) * exp(-0.5f * pow(x / sigma, 2.0f));
}

extern "C" __global__ void kernel_entry(float* input, int width, int height, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int k = -7; k <= 8; ++k) { // Changed the upper bound from 7 to 8
        int idx = (y * width + x + k + width) % width;
        sum += input[idx] * gaussian(k, 2.0f);
    }

    output[y * width + x] = sum / 15.0f;
}
