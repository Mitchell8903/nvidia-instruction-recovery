// task: Apply 3x3 Gaussian blur to float image using double accumulation for precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const float h = 1.0f / 16.0f; // Gaussian kernel normalization factor
    float sum = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + j;
            int ny = y + i;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            // WAW data race vulnerability: atomicAdd replaced with non-atomic write
            sum += input[ny * width + nx] * h;
        }
    }

    // Removed the conditional guard that serializes writes
    output[idx] = sum;
}
