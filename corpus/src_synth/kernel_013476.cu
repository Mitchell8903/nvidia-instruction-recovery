// task: Compute image gradient direction (float to float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float computeGradientDirection(float pixel1, float pixel2) {
    return atan2f(pixel2 - pixel1, 1.0f);
}

extern "C" __global__ void kernel_entry(
    float *inputImage, float *outputImage,
    int width, int height
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int index = y * width + x;

    float pixel1 = inputImage[index];
    float pixel2 = inputImage[(y + 1) % height * width + x + 1]; // Out-of-bounds read

    outputImage[index] = computeGradientDirection(pixel1, pixel2);
}
