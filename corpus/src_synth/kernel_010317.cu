// task: Calculate payoff for a basket call option on 2 assets (float).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *asset1_prices, float *asset2_prices, float *strike_price, float *payoffs, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Ensure bounds
    if (idx < 0 || idx >= n) return;

    float asset1_price = asset1_prices[idx];
    float asset2_price = asset2_prices[idx];

    // Calculate payoff for basket call option
    float payoff = max(asset1_price + asset2_price - *strike_price, 0.0f);
    payoffs[idx] = payoff;
}
