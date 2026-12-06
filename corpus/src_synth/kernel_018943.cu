// task: Windowed sum of Ix_squared (float, 5x5 window)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float windowed_sum(float* input, int width, int height, int x, int y) {
    float sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            if (x + i >= 0 && x + i < width && y + j >= 0 && y + j < height) {
                sum += input[(y + j) * width + (x + i)] * input[(y + j) * width + (x + i)];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* output, float* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        output[y * width + x] = windowed_sum(input, width, height, x, y);
    }
}
