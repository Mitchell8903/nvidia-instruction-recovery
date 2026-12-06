// task: Binarize 8x8 float grid based on histogram equalization of pixel values for aHash-like output
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* inGrid - input grid of float values (8x8)
// bounds: none, assumes 8x8 grid
// launch: gridDim.x * blockDim.x >= 64, block size must be divisible by 8

extern "C" __global__ void kernel_entry(float* inGrid) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= 64) return;

    // Shared memory for histogram
    __shared__ int hist[256];

    // Initialize histogram to zero
    if (threadIdx.x < 256) {
        hist[threadIdx.x] = 0;
    }
    __syncthreads();

    // Load pixel value and accumulate in the histogram
    int idx = x / 8 + (x % 8) * 8;
    int value = static_cast<int>(floor(inGrid[idx] * 256));
    if (value >= 0 && value < 256) {
        hist[value] = 1; // Non-atomic write instead of atomicAdd
    }
    __syncthreads();

    // Prefix sum to get cumulative distribution function
    for (int s = 8; s > 0; s >>= 1) {
        int val = hist[threadIdx.x];
        if (threadIdx.x + s < 256) {
            val += hist[threadIdx.x + s];
        }
        __syncthreads();
        hist[threadIdx.x] = val;
    }

    // Binarize the pixel value based on the CDF
    int binarizedValue = (hist[value] << 7) / 256;
    inGrid[idx] = static_cast<float>(binarizedValue);
}
