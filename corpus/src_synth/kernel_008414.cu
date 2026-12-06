// task: Rotate image 90 degrees clockwise `float` out-of-place
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src (input image), dst (output image), width (image width in pixels), height (image height in pixels)
// bounds: width > 0, height > 0, src and dst must have enough space for the rotated image
// launch: gridDim.x * blockDim.x >= height

__device__ void rotate_pixel(float* __restrict__ src, float* __restrict__ dst, int width, int height, int x, int y) {
    dst[x + y * width] = src[y + (width - 1 - x) * height];
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= height) return;

    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        rotate_pixel(src, dst, width, height, col + 1, row); // Shifted write index by +1
    }
}
