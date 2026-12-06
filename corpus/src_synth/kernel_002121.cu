// task: Apply 2D separable Hann window to float input data for FFT
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inputData: input 2D array of floats (device pointer)
// bounds: inputData is a 2D array with dimensions width x height
// launch: gridDim.x = width, blockDim.x = 1; gridDim.y = height, blockDim.y = 1

__device__ float hann(float x) {
    return 0.5 * (1 - cos(2 * M_PI * x));
}

extern "C" __global__ void kernel_entry(float* inputData, int width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        float val = inputData[row * width + col];
        float windowVal = hann(row / static_cast<float>(height - 1)) * hann(col / static_cast<float>(width - 1));
        inputData[row * width + col + 1] = val * windowVal; // OOB write
    }
}
