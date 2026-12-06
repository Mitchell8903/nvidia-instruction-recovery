// task: Compute fused Sobel magnitude and direction (float32, global memory)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output_magnitude, float* output_direction, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        return;
    }

    __shared__ float gx[3][3], gy[3][3];

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int idx = (y + i) * width + x + j;
            gx[i + 1][j + 1] = input[idx];
            gy[i + 1][j + 1] = input[idx];
        }
    }

    __syncthreads();

    float sum_gx = 0.0f, sum_gy = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum_gx += gx[i + 1][j + 1] * (-2 * (j == 0) + 1);
            sum_gy += gy[i + 1][j + 1] * (-2 * (i == 0) + 1);
        }
    }

    const float magnitude = sqrtf(sum_gx * sum_gx + sum_gy * sum_gy);
    const float direction = atan2f(sum_gy, sum_gx);

    output_magnitude[y * width + x] = magnitude;
    output_direction[y * width + x] = direction;
}
