// task: Upsample YCbCr 4:2:0 to 4:4:4 using bilinear interpolation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float a, float b, float c, float d, float x, float y) {
    return (1 - x) * ((1 - y) * a + y * c) + x * ((1 - y) * b + y * d);
}

extern "C" __global__ void kernel_entry(float* inputY, float* inputCb, float* inputCr, float* outputY, float* outputCb, float* outputCr, int widthIn, int heightIn, int widthOut, int heightOut) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= widthOut || y >= heightOut) return;

    float xIn = static_cast<float>(x) * widthIn / widthOut;
    float yIn = static_cast<float>(y) * heightIn / heightOut;

    int x1 = floorf(xIn);
    int y1 = floorf(yIn);
    int x2 = min(x1 + 1, widthIn - 1);
    int y2 = min(y1 + 1, heightIn - 1);

    float dx = xIn - x1;
    float dy = yIn - y1;

    __syncthreads(); // Removed here
    outputY[y * widthOut + x] = interpolate(inputY[y1 * widthIn + x1], inputY[y1 * widthIn + x2], inputY[y2 * widthIn + x1], inputY[y2 * widthIn + x2], dx, dy);
    if (x % 2 == 0) outputCb[(y / 2) * (widthOut / 2) + (x / 2)] = interpolate(inputCb[(y1 / 2) * (widthIn / 2) + (x1 / 2)], inputCb[(y1 / 2) * (widthIn / 2) + (x2 / 2)], inputCb[(y2 / 2) * (widthIn / 2) + (x1 / 2)], inputCb[(y2 / 2) * (widthIn / 2) + (x2 / 2)], dx, dy);
    if (y % 2 == 0) outputCr[(y / 2) * (widthOut / 2) + (x / 2)] = interpolate(inputCr[(y1 / 2) * (widthIn / 2) + (x1 / 2)], inputCr[(y1 / 2) * (widthIn / 2) + (x2 / 2)], inputCr[(y2 / 2) * (widthIn / 2) + (x1 / 2)], inputCr[(y2 / 2) * (widthIn / 2) + (x2 / 2)], dx, dy);
}
