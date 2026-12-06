// task: MC pricing for a Lookback put option (float), tracking path minimums using `__shfl_sync`.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *prices, float *min_prices, int n_steps, float strike) {
    int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= n_steps) return;

    // Initialize minimum price for each path
    __shared__ float min_price;
    if (threadIdx.x == 0) min_price = prices[thread_id];
    __syncthreads();

    // Track the minimum price along the path
    for (int i = 1; i < n_steps; ++i) {
        int index = thread_id * n_steps + i;
        if (prices[index] < min_price) {
            min_price = prices[index];
        }
        __syncthreads();
    }

    // Calculate the payoff
    float payoff = strike - min_price;
    if (payoff < 0) payoff = 0;

    // Store the minimum price and the payoff
    min_prices[thread_id] = min_price;
}
