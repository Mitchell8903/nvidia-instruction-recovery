// task: Apply a general 3x3 kernel convolution to a 2D grayscale image (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float* kernel, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int kX = x + i;
            int kY = y + j;

            if (kX >= 0 && kX < width && kY >= 0 && kY < height) {
                sum += input[kY * width + kX] * kernel[(i + 1) * 3 + (j + 1)];
            }
        }
    }

    output[y * width + x] = sum; // Removed __syncthreads() to introduce race
}
