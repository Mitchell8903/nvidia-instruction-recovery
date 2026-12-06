// task: Float 2D Discrete Cosine Transform (DCT-II)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float dct2(float x, int n) {
    const float pi = 3.14159265358979f;
    return (x * cos(pi * (2 * blockIdx.x + 1 - 1) * (blockIdx.y + 0.5f) / (2 * n)));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int k = 0; k < width; ++k) {
        if (threadIdx.x < 16) { // Introduce divergence
            __syncthreads();
        }
        sum += dct2(input[y * width + k], width);
    }
    output[y * width + x] = sum;
}
