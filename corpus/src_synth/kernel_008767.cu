// task: Subtractive blending (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: pointer to source image data, dst: pointer to destination image data, width: width of the images in pixels, height: height of the images in pixels
// bounds: src and dst must be aligned at least 16 bytes, width and height must be non-negative
// launch: grid-stride loop with blocks of any size
extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    __shared__ float sharedSrc[16][16];

    // Load data into shared memory
    sharedSrc[threadIdx.y][threadIdx.x] = src[idx];
    __syncthreads();

    // Perform subtractive blending
    dst[idx] = fmaxf(0.0f, sharedSrc[threadIdx.y][threadIdx.x] - 128.0f);
}
