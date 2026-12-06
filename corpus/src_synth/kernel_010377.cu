// task: Binomial tree pricing for a batch of options with varying volatilities (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   prices: input option prices, volatilities: input volatility values, time_steps: input number of time steps
// bounds: prices and volatilities have the same length, time_steps is a positive integer
// launch: grid stride loop over all options, block size determined by workload

__device__ float binomial_tree_price(float price, float volatility, int time_steps) {
    float dt = 1.0f / time_steps;
    float u = exp(volatility * sqrt(dt));
    float d = 1.0f / u;
    float p = (exp(0.5f * volatility * sqrt(dt)) - d) / (u - d);
    float discount = exp(-0.5f * volatility * volatility * dt);

    for (int j = 1; j < time_steps; ++j) {
        price = (p * price + (1.0f - p) * price * d) * discount;
    }

    return price * u;
}

extern "C" __global__ void kernel_entry(float* prices, float* volatilities, int* time_steps, float* results, int num_options) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_options) {
        // Remove the if (threadIdx.x == 0) guard
        results[idx] = binomial_tree_price(prices[idx], volatilities[idx], time_steps[idx]);
    }
}
