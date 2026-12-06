// task: Binomial tree pricing (European call, double) with pre-computed discount factors.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double binomial_tree(double s, double k, double r, double sigma, double t, int n) {
    const double dt = t / n;
    const double u = exp(sigma * sqrt(dt));
    const double d = 1.0 / u;
    const double p = (exp(r * dt) - d) / (u - d);
    __shared__ double tree[256];
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return 0.0f;

    // Initialize the last row of the binomial tree
    tree[idx] = max(s * pow(u, n - idx - 1) * pow(d, idx) - k, 0.0);
    __syncthreads();

    for (int i = n - 2; i >= 0; --i) {
        if (idx < i + 1) {
            // WAW data race vulnerability: remove the if guard
            tree[idx] = max(exp(-r * dt) * (p * tree[idx + 1] + (1.0 - p) * tree[idx]), s * pow(u, i - idx) * pow(d, idx) - k);
        }
        __syncthreads();
    }

    return exp(-r * t) * tree[0];
}

extern "C" __global__ void kernel_entry(double* stock_price, double strike_price, double risk_free_rate, double volatility, double time_to_maturity, int num_steps, double* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        result[idx] = binomial_tree(stock_price[idx], strike_price, risk_free_rate, volatility, time_to_maturity, num_steps);
    }
}
