// task: Gaussian kernel 2D extrapolation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    int width,
    int height,
    float sigma
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    __shared__ float shared[16][16];

    int tx = threadIdx.x % 16;
    int ty = threadIdx.y % 16;

    float sum = 0.0f;
    for (int ky = -2; ky <= 2; ++ky) {
        int srcY = y + ky;
        if (srcY < 0 || srcY >= height) continue;

        for (int kx = -2; kx <= 2; ++kx) {
            int srcX = x + kx;
            if (srcX < 0 || srcX >= width) continue;

            float dx = srcX - x;
            float dy = srcY - y;
            float distance = sqrtf(dx * dx + dy * dy);
            float weight = expf(-(distance * distance) / (2.0f * sigma * sigma));
            sum += input[srcY * width + srcX] * weight;
        }
    }

    shared[ty][tx] = sum;

    if (tx < 16 && ty < 16) {
        __syncthreads(); // Introduce divergence
        output[y * width + x] = shared[ty][tx];
    }
}
