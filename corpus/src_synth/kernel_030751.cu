// task: Waveguide synthesis update for a cylindrical bore (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* __restrict__ output, const float* __restrict__ input, int width, int height
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* __restrict__ output, const float* __restrict__ input, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            long long nx = x + dx;
            long long ny = y + dy;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * width + nx];
            }
        }
    }

    output[y * width + x] = sum / 9.0f; // OOB write
}
