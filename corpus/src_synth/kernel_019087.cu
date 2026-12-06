// task: Gaussian blur (half, 5x5 kernel, separable)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width in pixels, height: image height in pixels
// bounds: src must be at least (width * height) floats, dst must have the same size as src
// launch: gridDim.x * blockDim.x should cover all image pixels, blockDim.x and blockDim.y should be powers of 2

__device__ float gaussian(float x, float sigma) {
    return exp(-0.5f * x * x / (sigma * sigma)) / (sigma * sqrt(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, int width, int height, float sigma) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[5][5];

    // Load kernel into shared memory
    for (int ky = 0; ky < 5; ++ky) {
        for (int kx = 0; kx < 5; ++kx) {
            int idx = (y + ky - 2) * width + x + kx - 2;
            shared[ky][kx] = idx >= 0 && idx <= width * height ? src[idx + 1] : 0.0f; // oob read
        }
    }

    __syncthreads();

    float sum = 0.0f;

    // Apply kernel
    for (int ky = 0; ky < 5; ++ky) {
        for (int kx = 0; kx < 5; ++kx) {
            sum += shared[ky][kx] * gaussian(kx - 2, sigma);
        }
    }

    dst[y * width + x] = sum;
}
