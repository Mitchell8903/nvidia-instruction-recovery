// task: Raster 5x5 Gaussian blur (float, separable convolution, global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float gaussian[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    float sum = 0.0f;

    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int px = x + i;
            int py = y + j;

            if (px >= 0 && px < width && py >= 0 && py < height) {
                sum += input[py * width + px] * gaussian[i + 2];
            }
        }
    }

    // Removed __syncthreads() here
    output[y * width + x] = sum; // Race condition here
}
