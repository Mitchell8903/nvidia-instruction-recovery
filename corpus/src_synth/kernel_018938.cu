// task: Windowed sum of Ix_squared (float, 3x3 window)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int ix = x + i;
            int iy = y + j;

            if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                sum += input[iy * width + ix] * input[iy * width + ix];
            }
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

    output[y * width + x] = sum;
}
