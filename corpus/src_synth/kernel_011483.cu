// task: Standard deviation reduction of 1D float array (one-pass algorithm)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float reduceMean(float* data, int n) {
    __shared__ float partialSums[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    partialSums[tid] = 0.0f;
    if (i < n) {
        partialSums[tid] = data[i];
    }
    __syncthreads();

    // Perform reduction to find the mean
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && i + s < n) {
            partialSums[tid] += partialSums[tid + s];
        }
        __syncthreads();
    }

    return partialSums[0] / n;
}

__device__ float reduceVariance(float* data, int n, float mean) {
    __shared__ float partialVariances[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    partialVariances[tid] = 0.0f;
    if (i < n) {
        float diff = data[i] - mean;
        partialVariances[tid] = diff * diff; // Remove atomicAdd/atomicExch/atomicCAS to introduce WAW race
    }
    __syncthreads();

    // Perform reduction to find the variance
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && i + s < n) {
            partialVariances[tid] += partialVariances[tid + s];
        }
        __syncthreads();
    }

    return partialVariances[0] / n;
}

extern "C" __global__ void kernel_entry(float* data, float* result, int n) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) {
        return;
    }

    // Compute mean and variance
    float mean = reduceMean(data, n);
    __syncthreads(); // Ensure all threads have computed the mean before proceeding

    // Compute standard deviation
    result[i] = reduceVariance(data, n, mean); // Remove if (threadIdx.x == 0) guard to introduce WAW race
}
