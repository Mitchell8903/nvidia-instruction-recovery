// task: Apply batched 2D separable Hann window to float input data
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: pointer to input data, out: pointer to output data, sizeX: width of the input data, sizeY: height of the input data, kernelSizeX: width of the Hann window, kernelSizeY: height of the Hann window
// bounds: sizeX > 0, sizeY > 0, kernelSizeX <= sizeX, kernelSizeY <= sizeY
// launch: gridDim.x = (sizeX + 255) / 256, blockDim.x = 256, gridDim.y = (sizeY + 255) / 256, blockDim.y = 256

__device__ float hann(float x, int size) {
    return 0.5f * (1.0f - cos(2.0f * M_PI * x / (size - 1)));
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int sizeX, int sizeY, int kernelSizeX, int kernelSizeY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= sizeX || y >= sizeY) return;

    float sumX = 0.0f;
    for (int i = -kernelSizeX / 2; i <= kernelSizeX / 2; ++i) {
        int idx = x + i;
        if (idx < 0 || idx >= sizeX) continue;
        sumX += in[y * sizeX + idx] * hann(i + kernelSizeX / 2, kernelSizeX);
    }

    float sumY = 0.0f;
    for (int j = -kernelSizeY / 2; j <= kernelSizeY / 2; ++j) {
        int idy = y + j;
        if (idy < 0 || idy >= sizeY) continue;
        sumY += hann(j + kernelSizeY / 2, kernelSizeY);
    }

    out[y * sizeX + x] = sumX * sumY;
}
