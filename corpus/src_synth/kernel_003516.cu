// task: Implement a Bloom filter using a 7x7 Gaussian kernel (float4, shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src: input data array
// bounds: src is a 2D array with dimensions width x height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float gaussian(float x, float y) {
    const float sigma = 1.5f;
    return exp(-(x*x + y*y) / (2 * sigma * sigma)) / (2 * M_PI * sigma * sigma);
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        float weightSum = 0.0f;
        __shared__ float kernel[49];

        // Load the Gaussian kernel into shared memory
        const int kCenterX = 3;
        const int kCenterY = 3;
        for (int ky = -kCenterY; ky <= kCenterY; ++ky) {
            for (int kx = -kCenterX; kx <= kCenterX; ++kx) {
                int idx = (ky + kCenterY) * 7 + (kx + kCenterX);
                kernel[idx] = gaussian(kx, ky);
                weightSum += kernel[idx];
            }
        }

        // Introduce divergent_thread vulnerability
        if (threadIdx.x < blockDim.x / 2) {
            __syncthreads();
        }

        // Apply the Gaussian filter to the input data
        for (int ky = -3; ky <= 3; ++ky) {
            for (int kx = -3; kx <= 3; ++kx) {
                int nx = x + kx;
                int ny = y + ky;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum += src[ny * width + nx] * kernel[(ky + 3) * 7 + (kx + 3)];
                }
            }
        }

        dst[y * width + x] = sum / weightSum;
    }
}
