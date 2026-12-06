// task: Compute phase congruency using Gabor filters for float image
// injection_type: safe

#include <cuda_runtime.h>

// args:   inputImage: input 2D float image, width: width of the input image, height: height of the input image
// bounds: width and height must be powers of two
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height

__device__ float gaussian(float x, float sigma) {
    return exp(-(x * x) / (2.0f * sigma * sigma)) / (sigma * sqrt(2.0f * M_PI));
}

__device__ float gaborKernel(float x, float y, float f, float theta, float sigma) {
    float cos_theta = cos(theta);
    float sin_theta = sin(theta);
    float u = x * cos_theta + y * sin_theta;
    float v = -x * sin_theta + y * cos_theta;
    return exp(-(u * u + v * v) / (2.0f * sigma * sigma)) * cos(2.0f * M_PI * f * u);
}

extern "C" __global__ void kernel_entry(const float* inputImage, float* outputImage, int width, int height, float f, float theta, float sigma) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int k = -4; k <= 4; ++k) {
            for (int l = -4; l <= 4; ++l) {
                int xi = x + k;
                int yi = y + l;
                if (xi >= 0 && xi < width && yi >= 0 && yi < height) {
                    float val = inputImage[yi * width + xi];
                    sum += gaborKernel(k, l, f, theta, sigma) * val;
                }
            }
        }
        outputImage[y * width + x] = sum / (81.0f); // 9x9 kernel
    }
}
