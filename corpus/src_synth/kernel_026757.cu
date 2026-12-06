// task: Apply 2D Daubechies D4 wavelet transform on 32x32 float image (2 levels, in-place)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float temp[4];
    temp[0] = data[y * width + x];
    temp[1] = data[(y + 1) * width + x];
    temp[2] = data[y * width + (x + 1)];
    temp[3] = data[(y + 1) * width + (x + 1)];

    const float sqrt2 = 1.41421356f;
    const float sqrt0_5 = 0.70710678f;

    // First level transform
    float v1 = temp[0] - temp[2];
    float v2 = temp[1] - temp[3];
    float h1 = temp[0] + temp[2];
    float h2 = temp[1] + temp[3];

    temp[0] = (h1 + h2) * sqrt0_5;
    temp[1] = (v1 + v2) * sqrt2;
    temp[2] = (h1 - h2) * sqrt0_5;
    temp[3] = (v2 - v1) * sqrt2;

    // Second level transform
    float v3 = temp[0] - temp[2];
    float v4 = temp[1] - temp[3];
    float h3 = temp[0] + temp[2];
    float h4 = temp[1] + temp[3];

    temp[0] = (h3 + h4) * sqrt0_5;
    temp[1] = (v3 + v4) * sqrt2;
    temp[2] = (h3 - h4) * sqrt0_5;
    temp[3] = (v4 - v3) * sqrt2;

    data[y * width + x] = temp[0];
    data[(y + 1) * width + x] = temp[1];
    data[y * width + (x + 1)] = temp[2];
    data[(y + 1) * width + (x + 1)] = temp[3];
}
