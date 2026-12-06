// task: Compute AKAZE nonlinear scale-space (level 1, float, per-pixel conductance).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inputImage: float* - Input image data in float format, conductance: float* - Conductance values for each pixel
// bounds: inputImage width and height are multiples of blockDim.x and blockDim.y respectively
// launch: gridDim.x * blockDim.x equals the image width, gridDim.y * blockDim.y equals the image height

__device__ float computeNonlinearScaleSpace(float currentValue, float conductance) {
    return currentValue + conductance * currentValue * currentValue;
}

extern "C" __global__ void kernel_entry(float* inputImage, float* outputImage, float* conductance, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int index = y * width + x;
    float currentValue = inputImage[index];
    float newCurrentValue = computeNonlinearScaleSpace(currentValue, conductance[index]);

    outputImage[index + 1] = newCurrentValue; // Injection: write out of bounds
}
