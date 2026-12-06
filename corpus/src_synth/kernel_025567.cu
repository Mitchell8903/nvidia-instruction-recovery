// task: Apply Gaussian blur filter (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float sigma) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        float weightSum = 0.0f;
        const int radius = static_cast<int>(sigma * 3);
        __shared__ float shared[17][17];

        // Load data into shared memory
        for (int ky = -radius; ky <= radius; ++ky) {
            for (int kx = -radius; kx <= radius; ++kx) {
                int sx = x + kx;
                int sy = y + ky;
                if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                    shared[ky + radius][kx + radius] = input[sy * width + sx];
                } else {
                    shared[ky + radius][kx + radius] = 0.0f;
                }
            }
        }

        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

        // Apply Gaussian blur
        for (int ky = -radius; ky <= radius; ++ky) {
            for (int kx = -radius; kx <= radius; ++kx) {
                float weight = exp(-(kx * kx + ky * ky) / (2 * sigma * sigma));
                sum += shared[ky + radius][kx + radius] * weight;
                weightSum += weight;
            }
        }

        output[y * width + x] = sum / weightSum;
    }
}
