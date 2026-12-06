// task: Apply 3x3 Gaussian blur to float image, writing output via cudaSurfaceObject
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* inputImage, float* outputImage, float* kernel, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float Gaussian[9] = {1.0f / 273.0f, 4.0f / 273.0f, 1.0f / 273.0f,
                              4.0f / 273.0f, 16.0f / 273.0f, 4.0f / 273.0f,
                              1.0f / 273.0f, 4.0f / 273.0f, 1.0f / 273.0f};

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int neighborX = x + i;
            int neighborY = y + j;

            if (neighborX >= 0 && neighborX < width && neighborY >= 0 && neighborY < height) {
                sum += inputImage[neighborY * width + neighborX] * Gaussian[(i + 1) * 3 + j + 1];
            }
        }
    }

    outputImage[y * width + x] = sum;
}
