// task: Grayscale adaptive thresholding (float, local median window)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float window[9];

    // Load local median window
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = x + j;
            const int ny = y + i;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                window[(i + 1) * 3 + j + 1] = input[idx]; // Edge case: use self for out-of-bounds
            } else {
                window[(i + 1) * 3 + j + 1] = input[ny * width + nx];
            }
        }
    }

    // Sort the window and select the median
    for (int i = 0; i < 9; ++i) {
        for (int j = i + 1; j < 9; ++j) {
            if (window[i] > window[j]) {
                float temp = window[i];
                window[i] = window[j];
                window[j] = temp;
            }
        }
    }

    const float median = window[4];

    // Apply adaptive thresholding
    output[idx] = input[idx] < median ? 0.0f : 1.0f; // Removed __syncthreads() here
}
