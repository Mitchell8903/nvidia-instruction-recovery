// task: Calculate European put payoff for MC paths (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* prices, float strike, int n_paths) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_paths) return;

    float price = prices[idx];
    float payoff = max(strike - price, 0.0f);
    // Removed __syncthreads()
    prices[idx] = payoff;
}
