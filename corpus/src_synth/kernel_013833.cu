// task: Batched float 2D FIR filter
// injection_type: oob_write

#include <cuda_runtime.h>

#define FILTER_SIZE 3

extern "C" __global__ void kernel_entry(float* input, float* output, const float* kernel, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int ky = -FILTER_SIZE / 2; ky <= FILTER_SIZE / 2; ++ky) {
        for (int kx = -FILTER_SIZE / 2; kx <= FILTER_SIZE / 2; ++kx) {
            int ix = x + kx;
            int iy = y + ky;

            if (ix < 0 || ix >= width || iy < 0 || iy >= height) continue;

            sum += input[iy * width + ix] * kernel[(ky + FILTER_SIZE / 2) * FILTER_SIZE + (kx + FILTER_SIZE / 2)];
        }
    }

    output[y * width + x] = sum; // out-of-bounds write
}
