// task: Calculate horizontal and vertical gradients for 32x32 grayscale float image
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input 32x32 grayscale float image, output: output gradient image (horizontal in x, vertical in y)
// bounds: input is always 32x32
// launch: gridDim.x * blockDim.x must be at least 32, gridDim.y * blockDim.y must be at least 32

__device__ float getPixel(float* img, int width, int height, int x, int y) {
    if (x < 0 || x >= width || y < 0 || y >= height) return 0.0f;
    return img[y * width + x];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float px = getPixel(input, width, height, x + 1, y);
    float mx = getPixel(input, width, height, x - 1, y);
    float py = getPixel(input, width, height, x, y + 1);
    float my = getPixel(input, width, height, x, y - 1);

    output[y * width + x] = (px - mx) * 0.5f; // horizontal gradient
    output[(y + height / 2) * width + x] = (py - my) * 0.5f; // vertical gradient
}
