// task: Compute the skewness of a reward distribution (float, double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   rewards: float array containing the reward values
// bounds: rewards is not empty
// launch: 1D block and grid sizes are arbitrary; kernel handles varying sizes

__device__ float calculate_mean(float* rewards, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        sum += rewards[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sum /= n;
    }
    return sum;
}

__device__ float calculate_variance(float* rewards, int n, float mean) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float diff = rewards[i] - mean;
        sum += diff * diff;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sum /= n;
    }
    return sum;
}

__device__ float calculate_skewness(float* rewards, int n, float mean, float variance) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float diff = rewards[i] - mean;
        sum += diff * diff * diff;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sum /= n * sqrt(variance);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* rewards, int n, float* result) {
    float mean = calculate_mean(rewards, n);
    float variance = calculate_variance(rewards, n, mean);
    if (variance != 0.0f && threadIdx.x < blockDim.x - 1) { // Introduce divergence
        *result = calculate_skewness(rewards, n, mean, variance);
    } else {
        *result = 0.0f; // Undefined skewness when variance is zero
    }
}
