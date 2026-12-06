// task: Perform 2D bilinear interpolation on a grid stored in texture memory with boundary clamping (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float x00, float x10, float x01, float x11, float u, float v) {
    return (1.0f - u) * ((1.0f - v) * x00 + v * x01) + u * ((1.0f - v) * x10 + v * x11);
}

extern "C" __global__ void kernel_entry(float* outputImage, float* inputImage, int inputWidth, int inputHeight, int outputWidth, int outputHeight) {
    long long outIdx = (blockIdx.x + blockIdx.y * gridDim.x) * blockDim.x + threadIdx.x;
    if (outIdx >= static_cast<long long>(outputWidth * outputHeight)) return;

    int u = static_cast<int>(outIdx % outputWidth);
    int v = static_cast<int>(outIdx / outputWidth);

    float du = __fdividef(u, inputWidth - 1.0f);
    float dv = __fdividef(v, inputHeight - 1.0f);

    int x0 = max(0, min(inputWidth - 2, static_cast<int>(du * (inputWidth - 1))));
    int y0 = max(0, min(inputHeight - 2, static_cast<int>(dv * (inputHeight - 1))));
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    float x00 = inputImage[y0 * inputWidth + x0];
    float x10 = inputImage[y0 * inputWidth + x1];
    float x01 = inputImage[y1 * inputWidth + x0];
    float x11 = inputImage[y1 * inputWidth + x1];

    float interpolatedValue = interpolate(x00, x10, x01, x11, du - static_cast<float>(x0), dv - static_cast<float>(y0));

// Inject WAW data race
outputImage[outIdx] = interpolatedValue; // Removed atomicWrite
}
