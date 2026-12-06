// task: Calculate portfolio volatility (float, historical weighted standard deviation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *prices - historical prices, float *weights - weights of each price, int n - number of prices
// bounds: n > 0, prices[i] >= 0 for all i, weights[i] >= 0 for all i, sum(weights) = 1.0
// launch: grid-stride loop over prices

extern "C" __global__ void kernel_entry(float *prices, float *weights, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float price = prices[idx];
    float weight = weights[idx];

    __shared__ float sum_price_sq;
    __shared__ float sum_weighted_price;

    // Initialize shared memory
    if (threadIdx.x == 0) {
        sum_price_sq = 0.0f;
        sum_weighted_price = 0.0f;
    }
    __syncthreads();

    // Accumulate in shared memory
    atomicAdd(&sum_price_sq, price * price);
    atomicAdd(&sum_weighted_price, weight * price);

    // Move the barrier here to introduce the race
    __syncthreads();

    if (threadIdx.x == 0) {
        float mean = sum_weighted_price / n;
        float variance = (sum_price_sq / n) - (mean * mean);
        float volatility = sqrtf(variance);
        prices[idx] = volatility;
    }
}
