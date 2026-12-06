// task: Compute average (float) and standard deviation of asset prices at a given time step.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* prices - input array of asset prices, size is N
// bounds: N > 0, prices array is accessible
// launch: gridDim.x * blockDim.x >= N

__device__ float compute_mean(float* prices, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += prices[i];
    }
    // Removed __syncthreads()
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum += __shfl_down_sync(0xFFFFFFFF, sum, s);
        }
        // Removed __syncthreads()
    }
    return blockIdx.x == 0 ? sum : -1.0f;
}

__device__ float compute_variance(float* prices, int n, float mean) {
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum_sq += (prices[i] - mean) * (prices[i] - mean);
    }
    // Removed __syncthreads()
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum_sq += __shfl_down_sync(0xFFFFFFFF, sum_sq, s);
        }
        // Removed __syncthreads()
    }
    return blockIdx.x == 0 ? sum_sq : -1.0f;
}

extern "C" __global__ void kernel_entry(float* prices, float* mean_out, float* stddev_out) {
    int n = gridDim.x * blockDim.x;
    float mean = compute_mean(prices, n);
    if (blockIdx.x == 0) {
        *mean_out = mean; // Potential WAR race
    }
    __syncthreads();
    float variance = compute_variance(prices, n, mean);
    if (blockIdx.x == 0) {
        *stddev_out = sqrtf(variance); // Potential WAR race
    }
}
