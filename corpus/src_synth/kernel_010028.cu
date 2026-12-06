// task: Simulate GBM path (float) with explicit Euler scheme and __expf for speed.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   s0: initial stock price, mu: drift, sigma: volatility, dt: time step, n_steps: number of steps
// bounds: s0 > 0, mu and sigma are real numbers, dt > 0, n_steps > 0
// launch: (1, n_threads)
extern "C" __global__ void kernel_entry(float* d_prices, float s0, float mu, float sigma, float dt, int n_steps) {
    const int idx = threadIdx.x;
    if (idx >= n_steps) return;

    float* prices = &d_prices[idx];
    prices[0] = s0; // Original line

    for (int t = 1; t < n_steps; ++t) {
        float z = __sinf(__expf((float)t * dt)) - __cosf(__expf((float)t * dt)); // Box-Muller transform
        prices[t] = s0 * expf(mu * dt + sigma * z * sqrtf(dt)); // Non-atomic write instead of atomicAdd, atomicExch, or atomicCAS
    }
}
