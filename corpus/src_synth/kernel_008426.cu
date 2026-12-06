// task: Rotate image around custom center `float` out-of-place (bilinear)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: width of the image, height: height of the image, centerX: x-coordinate of rotation center, centerY: y-coordinate of rotation center, angle: rotation angle in degrees, scale: scaling factor
// bounds: width and height must be positive integers. src and dst pointers must point to valid memory locations with enough space for respective images.
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float interpolate(float a, float b, float c, float d, float u, float v) {
    return (1 - u) * ((1 - v) * a + v * c) + u * ((1 - v) * b + v * d);
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height, float centerX, float centerY, float angle, float scale) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float u = ((float)x - centerX) / width * scale;
        float v = ((float)y - centerY) / height * scale;
        float rotatedX = centerX + cosf(angle * 3.14159265358979f / 180.f) * u - sinf(angle * 3.14159265358979f / 180.f) * v;
        float rotatedY = centerY + sinf(angle * 3.14159265358979f / 180.f) * u + cosf(angle * 3.14159265358979f / 180.f) * v;

        int x1 = (int)floorf(rotatedX);
        int y1 = (int)floorf(rotatedY);
        int x2 = x1 + 1;
        int y2 = y1 + 1;

        float u1 = rotatedX - x1;
        float v1 = rotatedY - y1;

        if (x2 >= width) {
            x2 = width - 1;
            u1 = 1.0f;
        }
        if (y2 >= height) {
            y2 = height - 1;
            v1 = 1.0f;
        }

        float a = src[y1 * width + x1];
        float b = src[y1 * width + x2];
        float c = src[y2 * width + x1];
        float d = src[y2 * width + x2];

        dst[y * width + x] = interpolate(a, b, c, d, u1, v1);
    }
}
