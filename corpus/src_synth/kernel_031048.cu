// task: Compute edge detection attribute using Sobel operator 2D, single precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Input image data, width: Image width, height: Image height
// bounds: input is a 2D array of floats with dimensions [height][width]
// launch: Grid stride loop with full coverage

__device__ float sobel_x(float* img, int x, int y, int width) {
    if (x == 0 || x == width - 1) return 0;
    return img[(y + 0) * width + x - 1] * (-1.0f)
         + img[(y + 1) * width + x - 1] * (-2.0f)
         + img[(y + 2) * width + x - 1] * (-1.0f)
         + img[(y + 0) * width + x + 1] * (1.0f)
         + img[(y + 1) * width + x + 1] * (2.0f)
         + img[(y + 2) * width + x + 1] * (1.0f);
}

__device__ float sobel_y(float* img, int x, int y, int width) {
    if (y == 0 || y == width - 1) return 0;
    return img[(y - 1) * width + x + 0] * (-1.0f)
         + img[(y - 2) * width + x + 0] * (-2.0f)
         + img[(y - 1) * width + x + 1] * (-1.0f)
         + img[(y + 1) * width + x + 0] * (1.0f)
         + img[(y + 2) * width + x + 0] * (2.0f)
         + img[(y + 1) * width + x + 1] * (1.0f);
}

extern "C" __global__ void kernel_entry(float* output, float* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float gx = sobel_x(input, x - 1, y, width); // out-of-bounds read here
    float gy = sobel_y(input, x, y + 1, width);

    output[y * width + x] = sqrtf(gx * gx + gy * gy);
}
