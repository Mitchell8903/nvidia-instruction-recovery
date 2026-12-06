// task: Perform Bilinear image interpolation for float image (upsampling)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   srcWidth - width of the input image in pixels
// bounds: 0 <= x < srcWidth, 0 <= y < srcHeight
// launch: at least one block per row of the output image

__device__ float interpolate(float* data, int width, int height, float x, float y) {
    int x1 = floorf(x);
    int y1 = floorf(y);
    int x2 = min(x1 + 1, width - 1);
    int y2 = min(y1 + 1, height - 1);

    float q11 = data[y1 * width + x1];
    float q12 = data[y1 * width + x2]; // Missing __syncthreads() here
    float q21 = data[y2 * width + x1];
    float q22 = data[y2 * width + x2];

    float rx = x - x1;
    float ry = y - y1;

    return (1.0f - rx) * ((1.0f - ry) * q11 + ry * q21) + rx * ((1.0f - ry) * q12 + ry * q22);
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int srcWidth, int srcHeight, int dstWidth, int dstHeight) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= dstWidth) return;

    for (int y = blockIdx.y; y < dstHeight; y += gridDim.y * blockDim.y) {
        float interpolatedValue = interpolate(src, srcWidth, srcHeight, static_cast<float>(x), static_cast<float>(y));
        dst[y * dstWidth + x] = interpolatedValue;
    }
}
