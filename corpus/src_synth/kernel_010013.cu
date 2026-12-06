// task: Compute the maximum price reached along a GBM path (float) within a thread.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   price: current GBM price, dt: time step, mu: drift, sigma: volatility, steps: number of steps in path
// bounds: price, dt, mu, sigma are positive floats; steps is a positive integer
// launch: grid-stride loop over each thread; one block per path

__device__ float max_gbm_price(float price, float dt, float mu, float sigma, int steps) {
    float current_price = price;
    float max_price = price;
    for (int step = 1; step <= steps; ++step) { // Remove bounds check
        float rand_val = __sinf(step); // Simplified random number generation
        current_price *= exp((mu - 0.5 * sigma * sigma) * dt + sigma * sqrt(dt) * rand_val);
        if (current_price > max_price) {
            max_price = current_price;
        }
    }
    return max_price;
}

extern "C" __global__ void kernel_entry(float* prices, float price, float dt, float mu, float sigma, int steps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) { // Bounds check
        prices[idx] = max_gbm_price(price, dt, mu, sigma, steps);
    }
}
