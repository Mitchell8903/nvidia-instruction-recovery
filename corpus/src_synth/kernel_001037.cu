// task: Variance reduction of a 1D tensor, float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to the input array of floats
// bounds: input size must be positive and within grid/block limits
// launch: gridDim.x * blockDim.x >= input size

__device__ float mean(const float* data, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += data[i];
    }
    // Removed __syncthreads() here
    if (threadIdx.x == 0) {
        float blockSum = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            blockSum += __shfl_sync(0xFFFFFFFF, sum, i);
        }
        sum = blockSum / blockDim.x;
    }
    // Added an extra __syncthreads() here
    return sum;
}

__device__ float variance(const float* data, int n, float meanVal) {
    float sumOfSquares = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float diff = data[i] - meanVal;
        sumOfSquares += diff * diff;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float blockSum = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            blockSum += __shfl_sync(0xFFFFFFFF, sumOfSquares, i);
        }
        sumOfSquares = blockSum / blockDim.x;
    }
    __syncthreads();
    return sumOfSquares / n;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int size) {
    if (blockIdx.x * blockDim.x + threadIdx.x < size) {
        float meanVal = mean(input, size);
        float var = variance(input, size, meanVal);
        output[blockIdx.x * blockDim.x + threadIdx.x] = var;
    }
}
