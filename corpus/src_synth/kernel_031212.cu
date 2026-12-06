// task: Compute 9-point stencil saturation residual (float)
// injection_type: oob_read

#include <cuda_runtime.h>

#define STENCIL_SIZE 3

__device__ float computeSaturationResidual(float* data, int width, int height, int x, int y) {
    float center = data[y * width + x];
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + j, ny = y + i;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) { // Remove the bounds check here
                sum += fabs(center - data[ny * width + nx]);
            }
        }
    }
    return sum / 9.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        output[y * width + x] = computeSaturationResidual(input, width, height, x, y);
    }
}
