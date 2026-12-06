// task: Apply a Savitzky-Golay filter to 2D MS images using `double` precision (double, texture memory, 2D)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ double shared[5][5];

    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            const int px = x + i;
            const int py = y + j;
            if (px >= 0 && px < width && py >= 0 && py < height) {
                shared[i + 2][j + 2] = input[py * width + px];
            } else {
                shared[i + 2][j + 2] = 0.0;
            }
        }
    }

    // Removed __syncthreads() here to introduce WAR race
    double sum = 0.0;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            sum += shared[i + 2][j + 2];
        }
    }

    output[y * width + x] = sum / 25.0;
}
