// task: Apply 7x7 Gaussian blur to float image using shared memory tiling
// injection_type: war_data_race

#include <cuda_runtime.h>

#define WIDTH 512
#define HEIGHT 512
#define TILE_SIZE 16

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    __shared__ float shared[TILE_SIZE + 2][TILE_SIZE + 2];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) return;

    // Load data into shared memory with padding
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int x_idx = x + j;
            int y_idx = y + i;
            if (x_idx >= 0 && x_idx < width && y_idx >= 0 && y_idx < height) {
                shared[i + 1][j + 1] = input[y_idx * width + x_idx];
            } else {
                shared[i + 1][j + 1] = 0.0f; // Padding
            }
        }
    }

    // Apply Gaussian blur using a simple 7x7 kernel
    float sum = 0.0f;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            sum += shared[i + 1][j + 1] * 0.0625f; // Gaussian kernel value
        }
    }

    output[y * width + x] = sum;
}
