// task: Compute Gaussian blur 7x7 (half, texture memory, linear interpolation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height, scale: scaling factor
// bounds: width and height are at least 7x7
// launch: grid stride loop with shared memory for local cache

__device__ float gaussian(float x) {
    return exp(-(x * x) / (2.0f * 1.5f * 1.5f)) / (1.5f * sqrt(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int width, int height, float scale) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[7][7];

    const int baseX = x - 3;
    const int baseY = y - 3;

    for (int j = 0; j < 7; ++j) {
        for (int i = 0; i < 7; ++i) {
            int px = __umul24(baseX + i, scale);
            int py = __umul24(baseY + j, scale);

            if (px >= 0 && px < width && py >= 0 && py < height) {
                shared[j][i] = in[py * width + px];
            } else {
                shared[j][i] = 0.0f;
            }
        }
    }

    // Injected barrier divergence
    if (threadIdx.x < blockDim.x - 1) __syncthreads();

    float result = 0.0f;
    for (int j = 0; j < 7; ++j) {
        for (int i = 0; i < 7; ++i) {
            result += shared[j][i] * gaussian(i - 3);
        }
    }

    out[y * width + x] = result;
}
