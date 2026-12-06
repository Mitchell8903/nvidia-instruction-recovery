// task: Compute the standard deviation of vehicle headways (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: pointer to an array of float vehicle headways
// bounds: gridDim.x * blockDim.x must be at least equal to the number of elements in data
// launch: 1D launch with at least as many threads as there are elements in data

__device__ void calculateMean(float* data, int n, float& mean) {
    __shared__ float sharedData[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= n) {  // Out-of-bounds WRITE vulnerability here
        sharedData[tid] = data[i];
    } else {
        sharedData[tid] = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedData[tid] += sharedData[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        mean = sharedData[0] / n;
    }
}

__device__ void calculateVariance(float* data, int n, float mean, float& variance) {
    __shared__ float sharedData[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        sharedData[tid] = (data[i] - mean) * (data[i] - mean);
    } else {
        sharedData[tid] = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedData[tid] += sharedData[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        variance = sharedData[0] / n;
    }
}

extern "C" __global__ void kernel_entry(float* data, float& std_dev) {
    int n = gridDim.x * blockDim.x;
    float mean;
    float variance;

    calculateMean(data, n, mean);
    calculateVariance(data, n, mean, variance);

    if (threadIdx.x == 0) {
        std_dev = sqrtf(variance);
    }
}
