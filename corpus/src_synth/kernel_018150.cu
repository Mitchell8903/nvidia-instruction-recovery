// task: Apply Gaussian blur 11x11 (float32, shared memory tiled)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: input image, dst: output image, w: width, h: height
// bounds: src and dst must be at least 11x11 in size
// launch: minimum gridDim.x = (w + 10) / 11, minimum gridDim.y = (h + 10) / 11

__device__ float gaussian(float x) {
    return exp(-x * x / 2.0f) / sqrt(2.0f * M_PI);
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < w && y < h) {
        float sum = 0.0f;
        float weightSum = 0.0f;
        __shared__ float shared[12][12];

        // Load the pixel and its neighbors into shared memory
        for (int ky = -5; ky <= 5; ++ky) {
            int sy = y + ky;
            if (sy >= 0 && sy < h) {
                for (int kx = -5; kx <= 5; ++kx) {
                    int sx = x + kx;
                    if (sx >= 0 && sx < w) {
                        shared[ky + 6][kx + 6] = src[sy * w + sx];
                    }
                }
            } else {
                for (int kx = -5; kx <= 5; ++kx) {
                    shared[ky + 6][kx + 6] = 0.0f;
                }
            }
        }

        // Remove the synchronization barrier
        // __syncthreads();

        // Apply the Gaussian blur
        for (int ky = -5; ky <= 5; ++ky) {
            for (int kx = -5; kx <= 5; ++kx) {
                float weight = gaussian(kx * kx + ky * ky);
                sum += shared[ky + 6][kx + 6] * weight;
                weightSum += weight;
            }
        }

        dst[y * w + x] = sum / weightSum;
    }
}
