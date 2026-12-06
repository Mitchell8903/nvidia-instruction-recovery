// task: Adaptive histogram equalization (uint8, per-tile histogram, bilinear interpolation)
// injection_type: oob_write

// args:   in: input image data, out: output image data, width: image width, height: image height, tileWidth: tile width, tileHeight: tile height
// bounds: width > 0, height > 0, tileWidth > 0, tileHeight > 0, in and out are of size width * height
// launch: gridDim.x = (width + tileWidth - 1) / tileWidth, gridDim.y = (height + tileHeight - 1) / tileHeight, blockDim.x = tileWidth, blockDim.y = tileHeight

#include <cuda_runtime.h>

__device__ float mapValue(float value, float minVal, float maxVal, float newMinVal, float newMaxVal) {
    return (value - minVal) * (newMaxVal - newMinVal) / (maxVal - minVal) + newMinVal;
}

extern "C" __global__ void kernel_entry(unsigned char* in, unsigned char* out, int width, int height, int tileWidth, int tileHeight) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;

    unsigned char pixelValue = in[idx];
    float normalizedValue = mapValue(pixelValue, 0.0f, 255.0f, 0.0f, tileWidth * tileHeight - 1);

    int lowerIdx = (int)normalizedValue;
    float fraction = normalizedValue - lowerIdx;

    if (lowerIdx >= tileWidth * tileHeight - 1 || lowerIdx < 0) return;

    int upperIdx = lowerIdx + 1; // OOB WRITE: shifted by +1

    int lowerX = lowerIdx % tileWidth;
    int lowerY = lowerIdx / tileWidth;

    int upperX = upperIdx % tileWidth;
    int upperY = upperIdx / tileHeight;

    if (upperX >= tileWidth || upperY >= tileHeight) return;

    unsigned char lowerValue = in[lowerY * width + lowerX];
    unsigned char upperValue = in[upperY * width + upperX];

    float interpolatedValue = mapValue(fraction, 0.0f, 1.0f, lowerValue, upperValue);

    out[idx] = (unsigned char)interpolatedValue;
}
