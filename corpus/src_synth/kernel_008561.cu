// task: RGB Box filter 3x3 (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float interpolate(float a, float b, float w) {
    return a * (1 - w) + b * w;
}

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float sum_r = 0, sum_g = 0, sum_b = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                continue;
            }

            sum_r += input[(ny * width + nx) * 3] * (i == 0 ? 1 : 2);
            sum_g += input[(ny * width + nx) * 3 + 1] * (j == 0 ? 1 : 2);
            sum_b += input[(ny * width + nx) * 3 + 2] * (j == 0 ? 1 : 2);
        }
    }

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    output[y * width * 3 + x * 3] = interpolate(sum_r, 0.0f, 1.5f);
    output[y * width * 3 + x * 3 + 1] = interpolate(sum_g, 0.0f, 1.5f);
    output[y * width * 3 + x * 3 + 2] = interpolate(sum_b, 0.0f, 1.5f);
}
