// task: Rotate an image by an angle (float)
// injection_type: oob_read

#include <cuda_runtime.h>

#define PI 3.14159265358979f

__device__ float clamp(float value, float min, float max) {
    return fmin(fmax(value, min), max);
}

__device__ float degreesToRadians(float degrees) {
    return degrees * (PI / 180.0f);
}

__device__ float interpolate(float a, float b, float t) {
    return a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(
    char* inputImage,
    char* outputImage,
    int imageWidth,
    int imageHeight,
    float centerX,
    float centerY,
    float angle
) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= imageWidth || y >= imageHeight) {
        return;
    }

    const float radAngle = degreesToRadians(angle);
    const float cosA = cosf(radAngle);
    const float sinA = sinf(radAngle);

    const long long srcX = clamp(
        centerX + (float(x) - centerX) * cosA - (float(y) - centerY) * sinA,
        0.0f,
        imageWidth - 1.0f
    );
    const long long srcY = clamp(
        centerY + (float(x) - centerX) * sinA + (float(y) - centerY) * cosA,
        0.0f,
        imageHeight - 1.0f
    );

    const char* srcPixel = inputImage + ((srcY * imageWidth + srcX) << 2);
    char* dstPixel = outputImage + ((y * imageWidth + x) << 2);

    for (int i = 0; i <= 4; ++i) { // Out-of-bounds read here
        dstPixel[i] = srcPixel[i];
    }
}
