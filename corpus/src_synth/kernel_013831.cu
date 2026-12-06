// task: Double 2D separable FIR filter
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float *input,
    float *output,
    const float *kernelX,
    const float *kernelY,
    int width,
    int height,
    int kernelSizeX,
    int kernelSizeY) {
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sumX = 0.0f;
    for (int k = -kernelSizeX / 2; k <= kernelSizeX / 2; ++k) {
        int idx = x + k; // Remove bounds guard
        sumX += input[y * width + idx] * kernelX[k + kernelSizeX / 2];
    }

    __syncthreads();

    float sumY = 0.0f;
    for (int k = -kernelSizeY / 2; k <= kernelSizeY / 2; ++k) {
        int idx = y + k; // Remove bounds guard
        sumY += sumX * kernelY[k + kernelSizeY / 2];
    }

    output[y * width + x] = sumY;
}
