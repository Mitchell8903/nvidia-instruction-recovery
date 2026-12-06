// task: 2D inverse Db4 DWT separable convolution for columns (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Perform inverse Db4 DWT separable convolution for columns
    float result = 0.0f;
    const float h[5] = {-1.0 / 8.0, 3.0 / 8.0, 3.0 / 8.0, -1.0 / 8.0}; // Coefficients for inverse Db4

    int half_width = width >> 1;
    for (int i = -2; i <= 2; ++i) {
        int idx = x + (y + i) * width;
        if (idx >= 0 && idx < width * height) {
            result += input[idx] * h[i + 2];
        }
    }

    // Introduce WAW data race by removing the atomicAdd
    output[y * width + x] = result; // Non-atomic write instead of atomicAdd
}
