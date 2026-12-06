// task: Evaluate objective function (float) for Heston calibration by summing squared errors of simulated vs market prices.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float objective_function(float price_simulated, float price_market) {
    return (price_simulated - price_market) * (price_simulated - price_market);
}

extern "C" __global__ void kernel_entry(const float *prices_simulated, const float *prices_market, float *objective_values, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && threadIdx.x % 2 == 0) {  // Injected divergence
        __syncthreads();
    }
    if (idx < n) {
        objective_values[idx] = objective_function(prices_simulated[idx], prices_market[idx]);
    }
}
