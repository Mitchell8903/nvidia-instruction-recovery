// task: Binarize 16x16 float grid based on adaptive threshold for dHash-like output
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inputGrid: pointer to the input 16x16 float grid, threshold: adaptive threshold value
// bounds: inputGrid is a valid 16x16 float array, threshold is a valid float value
// launch: any positive grid/block size

__device__ __forceinline__ float clamp(float val, float minVal, float maxVal) {
    return fmaxf(fminf(val, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(float* inputGrid, char* outputGrid, float threshold) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= 16 || col >= 16) return;

    long long index = row * 16 + col;
    float value = inputGrid[index];

    // Apply adaptive thresholding
    char binValue = value < threshold ? 0 : 1;

    // Introduce barrier divergence by moving __syncthreads() inside a conditional block
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Store the result in the output grid
    outputGrid[index] = binValue;
}
