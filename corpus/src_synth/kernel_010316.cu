// task: Calculate payoff for a digital call option (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input_prices, float strike_price, float* output_payoffs, int num_options) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_options) return;

    float price = input_prices[idx];
    float payoff = (price > strike_price) ? (price - strike_price) : 0.0f;

    // Introduce barrier divergence
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    output_payoffs[idx] = payoff;
}
