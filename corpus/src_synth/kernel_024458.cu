// task: Bicubic 2D image interpolation for image rotation (backward mapping)
// injection_type: safe

#include <cuda_runtime.h>

// args:   imgIn: input image data, width: input image width, height: input image height, angle: rotation angle in degrees, outWidth: output image width, outHeight: output image height, imgOut: output image data
// bounds: imgIn dimensions match provided width and height, angle is a float representing the rotation in degrees
// launch: grid-stride loop with block size of 16x16

__device__ float cubicInterpolation(float x[], float y) {
    float a0 = -0.5f * x[3] + 2.0f * x[2] - 2.5f * x[1] + 1.0f;
    float a1 = 1.5f * x[3] - 4.5f * x[2] + 4.0f * x[1] - 1.0f;
    float a2 = -0.5f * x[3] + 0.5f * x[1];
    float a3 = x[2];

    return a0 * y * y * y + a1 * y * y + a2 * y + a3;
}

extern "C" __global__ void kernel_entry(float* imgIn, int width, int height, float angle, int outWidth, int outHeight, float* imgOut) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < outWidth && y < outHeight) {
        float theta = angle * 3.141592653589793f / 180.0f;
        float cosTheta = cos(theta);
        float sinTheta = sin(theta);

        int xSrc = (int)((x + 0.5f) / outWidth * width - 0.5f);
        int ySrc = (int)((y + 0.5f) / outHeight * height - 0.5f);

        if (xSrc >= 0 && xSrc < width && ySrc >= 0 && ySrc < height) {
            float dx = (x + 0.5f) / outWidth * width - (xSrc + 0.5f);
            float dy = (y + 0.5f) / outHeight * height - (ySrc + 0.5f);

            float v1 = imgIn[ySrc * width + xSrc];
            float v2 = (xSrc + 1 < width) ? imgIn[ySrc * width + (xSrc + 1)] : v1;
            float v3 = (xSrc - 1 >= 0) ? imgIn[ySrc * width + (xSrc - 1)] : v1;

            float u1 = imgIn[(ySrc + 1) * width + xSrc];
            float u2 = ((ySrc + 1) < height) ? imgIn[(ySrc + 1) * width + (xSrc + 1)] : u1;
            float u3 = ((ySrc - 1) >= 0) ? imgIn[(ySrc - 1) * width + xSrc] : u1;

            imgOut[y * outWidth + x] = cubicInterpolation(&v1, dx) * cosTheta + cubicInterpolation(&v2, dx) * sinTheta +
                                       cubicInterpolation(&u1, dy) * (-sinTheta) + cubicInterpolation(&u2, dy) * cosTheta;
        } else {
            imgOut[y * outWidth + x] = 0.0f;
        }
    }
}
