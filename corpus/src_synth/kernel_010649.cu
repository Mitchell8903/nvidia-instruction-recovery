// task: Binomial tree pricing (American Call, float) using `cooperative_groups::grid_group` for cross-grid synchronization.
// injection_type: divergent_thread

#include <cuda_runtime.h>
#include <cooperative_groups.h>

extern "C" __global__ void kernel_entry(float* stock_prices, float strike_price, float risk_free_rate, float volatility, int steps, int grid_size) {
    cooperative_groups::grid_group g = cooperative_groups::this_grid();
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    // Initialize binomial tree
    float dt = 1.0f / steps;
    float u = exp(volatility * sqrt(dt));
    float d = 1.0f / u;
    float p = (exp(risk_free_rate * dt) - d) / (u - d);

    __shared__ float binomial_tree[256];
    if (threadIdx.x < steps + 1) {
        binomial_tree[threadIdx.x] = stock_prices[idx] * pow(u, steps - threadIdx.x) * pow(d, threadIdx.x);
    }
    __syncthreads();

    // Grid-stride loop to calculate option values
    for (int stride = (steps + blockDim.x - 1) / blockDim.x; stride > 0; stride /= 2) {
        if (threadIdx.x < stride && (idx % stride) == 0) {
            int j = idx + stride;
            binomial_tree[threadIdx.x] = max(binomial_tree[threadIdx.x], binomial_tree[j]);
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x < steps / 2) {
        __syncthreads();
    }

    // Write final option value to global memory
    if (threadIdx.x == 0) {
        stock_prices[idx] = binomial_tree[0];
    }
}
