// task: Apply a custom thresholding function to 2D wavelet coefficients (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: double* - pointer to the input 2D wavelet coefficients
// bounds: input is allocated with dimensions width * height, where width and height are multiples of blockDim.x and blockDim.y respectively.
// launch: gridDim.x * blockDim.x must be equal to width, gridDim.y * blockDim.y must be equal to height.

__device__ double applyThreshold(double value, double threshold) {
    return (value > threshold) ? value : 0.0;
}

extern "C" __global__ void kernel_entry(double* input, int width, int height, double threshold) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) return;

    // Apply thresholding function
    __shared__ double sharedInput[16][16];
    sharedInput[threadIdx.y][threadIdx.x] = input[y * width + x];

    // Swap the order of read and write that cause WAR
    double result = applyThreshold(sharedInput[threadIdx.y][threadIdx.x], threshold);

    // Write back to global memory (without sync)
    input[y * width + x] = result;
}
