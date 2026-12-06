// task: Perform thresholding on a 2D image (float to int8)
// injection_type: safe

#include <cuda_runtime.h>

// args:   inputImage: float* - Pointer to the input image data
// bounds: width and height are positive integers, pixels are in [0, 1]
// launch: grid stride loop with (width, height) block size

__device__ __forceinline__ int8_t threshold(float value) {
    return value > 0.5f ? 255 : 0;
}

extern "C" __global__ void kernel_entry(float* inputImage, int8_t* outputImage, int width, int height) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x + blockIdx.y * blockDim.y * blockDim.x;
    if (index >= width * height) return;

    float pixelValue = inputImage[index];
    outputImage[index] = threshold(pixelValue);
}
