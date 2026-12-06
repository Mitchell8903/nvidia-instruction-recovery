// task: Lanczos3 filter 2D interpolation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float lanczos3(float x) {
    if (x < -3 || x > 3) return 0;
    if (fabsf(x) < 1) return 1 - x * x * x / 6;
    if (fabsf(x) < 2) return 4 - x * x * x;
    return 0;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0;
    for (int dx = -2; dx <= 2; ++dx) {
        for (int dy = -2; dy <= 2; ++dy) {
            int i = x + dx;
            int j = y + dy;
            if (i >= 0 && i < width && j >= 0 && j < height) {
                float weight = lanczos3((x + 0.5f - i) / 2);
                if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
                sum += input[j * width + i] * weight;
            }
        }
    }

    output[y * width + x] = sum;
}
