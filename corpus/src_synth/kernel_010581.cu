// task: MC pricing for a Barrier Up-and-Out Call (float) where the barrier is also time-dependent.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* prices, float S0, float K, float r, float v, float T, int n_steps) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_steps) return;

    // Initialize variables
    float dt = T / n_steps;
    float s = S0;
    float u = exp(v * sqrt(dt));
    float d = 1.0f / u;
    float p = (exp(r * dt) - d) / (u - d);
    float discount_factor = exp(-r * dt);

    // Initialize shared memory
    __shared__ float shared_prices[256];
    int local_idx = threadIdx.x;
    shared_prices[local_idx] = s;

    for (int i = 1; i <= idx; ++i) {
        s = shared_prices[(local_idx + 1) % 256] * (u - d);
        __syncthreads(); // Move sync before write
        shared_prices[local_idx] = s;
    }

    float payoff = max(0.0f, s - K);
    prices[idx] = payoff * discount_factor;

    // Apply barrier condition
    for (int i = idx + 1; i < n_steps; ++i) {
        if (shared_prices[(local_idx + 1) % 256] > K) {
            prices[i] = 0.0f;
            break;
        }
        s = shared_prices[(local_idx + 1) % 256] * (u - d);
        __syncthreads();
        shared_prices[local_idx] = s;
    }
}
