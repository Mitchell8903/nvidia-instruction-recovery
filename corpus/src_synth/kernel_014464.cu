// task: 2D forward Haar DWT using a single kernel for both rows and columns (float)
// injection_type: safe

// args:   input: pointer to input 2D data array, sizeX: width of input, sizeY: height of input
// bounds: sizeX and sizeY must be powers of two
// launch: gridDim.x should be log2(sizeX), blockDim.x should be 16; gridDim.y should be log2(sizeY), blockDim.y should be 16

#include <cuda_runtime.h>

__device__ float computeHaar(float a, float b) {
    return (a + b) / 2.0f;
}

__device__ float computeDaubechiesLowPass(float a, float b) {
    return (a - b) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* input, int sizeX, int sizeY) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= sizeY || col >= sizeX) return;

    // Process rows
    if (col % 2 == 0) {
        input[row * sizeX + col] = computeHaar(input[row * sizeX + col], input[row * sizeX + col + 1]);
    } else {
        input[row * sizeX + col - 1] = computeDaubechiesLowPass(input[row * sizeX + col - 1], input[row * sizeX + col]);
    }

    // Process columns
    if (row % 2 == 0) {
        input[row * sizeX + col] = computeHaar(input[row * sizeX + col], input[(row + 1) * sizeX + col]);
    } else {
        input[(row - 1) * sizeX + col] = computeDaubechiesLowPass(input[(row - 1) * sizeX + col], input[row * sizeX + col]);
    }
}
