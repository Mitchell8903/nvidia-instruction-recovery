// task: Bilinear 2D image interpolation for image rotation (backward mapping)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: input image width, height: input image height, angle: rotation angle in degrees
// bounds: src dimensions are non-negative, dst dimensions are non-negative, angle is within valid range for rotation
// launch: grid-stride loop over pixels in dst, block size does not affect correctness

__device__ float interpolate(float* src, int width, int height, float x, float y) {
    int x1 = floorf(x);
    int y1 = floorf(y);
    int x2 = x1 + 1;
    int y2 = y1 + 1;

    if (x2 >= width) x2 = width - 1;
    if (y2 >= height) y2 = height - 1;

    float dx = x - x1;
    float dy = y - y1;

    float q11 = src[y1 * width + x1];
    float q12 = src[y1 * width + x2];
    float q21 = src[y2 * width + x1];
    float q22 = src[y2 * width + x2];

    return (1 - dx) * ((1 - dy) * q11 + dy * q21) + dx * ((1 - dy) * q12 + dy * q22);
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height, int outputWidth, int outputHeight, float angle) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < outputWidth && y < outputHeight) {
        float radians = angle * 3.141592653589793f / 180.0f;
        float cx = width * 0.5f;
        float cy = height * 0.5f;

        float xx = (x - outputWidth * 0.5f) * cos(radians) + (y - outputHeight * 0.5f) * sin(radians);
        float yy = -(x - outputWidth * 0.5f) * sin(radians) + (y - outputHeight * 0.5f) * cos(radians);

        xx += cx;
        yy += cy;

        dst[y * outputWidth + x] = interpolate(src, width, height, xx, yy);
    }
}
