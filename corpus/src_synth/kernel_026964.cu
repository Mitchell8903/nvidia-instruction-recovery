// task: Extract watermark from multi-level DWT coefficients for `float` images using a predefined mask.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inputImage (input float image), watermarkedImage (output float image), mask (input float mask)
// bounds: inputImage is size [height * width], watermarkedImage and mask are same size as inputImage
// launch: blockDim.x = 32, blockDim.y = 8, gridDim.x * blockDim.x <= width, gridDim.y * blockDim.y <= height

__device__ float applyMask(float pixel, float maskValue) {
    return pixel * maskValue;
}

extern "C" __global__ void kernel_entry(float* inputImage, float* watermarkedImage, float* mask, int width, int height) {
    const long long index = blockIdx.y * blockDim.y * width + blockIdx.x * blockDim.x + threadIdx.y * width + threadIdx.x;

    if (index >= static_cast<long long>(width * height)) return;

    float pixel = inputImage[index];
    float maskValue = mask[index];

    // WAW race injection
    watermarkedImage[index] = applyMask(pixel, 2.0f); // Change this to a non-atomic write
}
