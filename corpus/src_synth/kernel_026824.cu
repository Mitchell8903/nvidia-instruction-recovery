// task: Binarize 16x16 float grid based on a local adaptive threshold (mean of 3x3 neighborhood) for aHash-like output
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[3][3];
    int idx = y * width + x;

    // Load data into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int sx = x + i;
            int sy = y + j;
            if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                shared[i + 1][j + 1] = input[sy * width + sx];
            } else {
                shared[i + 1][j + 1] = 0.0f;
            }
        }
    }
    __syncthreads();

    // Compute local mean
    float sum = 0.0f;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            sum += shared[i][j];
        }
    }
    float mean = sum / 9.0f;

    // Binarize based on local mean
    output[idx] = input[idx] > mean ? 1.0f : 0.0f;
}
