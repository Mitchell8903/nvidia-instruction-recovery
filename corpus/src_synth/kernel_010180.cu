// task: Compute logarithm (float) of asset prices for log-returns.
// injection_type: war_data_race

#include <cuda_runtime.h>
#define LOG_BASE 2.71828f

__device__ float log_base_2(float value) {
    return log(value) / log(LOG_BASE);
}

extern "C" __global__ void kernel_entry(float* prices, float* log_returns, int num_prices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_prices) return;

    if (prices[idx] <= 0.0f) {
        log_returns[idx] = -1.0f; // Indicate error or invalid input
    } else {
        float log_val = log_base_2(prices[idx]);
        log_returns[idx] = log_val; // Remove __syncthreads() here to create WAR race
    }
}
