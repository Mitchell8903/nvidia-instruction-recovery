// task: Calculate Lookback call payoff (max path price) for MC (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* prices, int* lookback_values, float strike, int n_steps, int batch_size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bid = blockIdx.y;

    if (tid >= n_steps || bid >= batch_size) return;

    __shared__ float shared_prices[128];

    // Load prices into shared memory
    if (tid < n_steps) {
        shared_prices[tid] = prices[bid * n_steps + tid];
    }
    __syncthreads();

    // Calculate lookback value for this path
    float max_price = -__FLT_MAX__;
    for (int i = 0; i < n_steps; ++i) {
        if (shared_prices[i] > max_price) {
            max_price = shared_prices[i];
        }
    }

    // Introduce barrier divergence by moving __syncthreads() inside a conditional branch
    if (tid % 2 == 0) {
        __syncthreads();
    }

    // Store lookback value in global memory
    lookback_values[bid * n_steps + tid] = max_price;
}
