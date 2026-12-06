// task: Calculate spread option payoff (double) on two assets, difference of assets.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   price1: double pointer to asset 1 prices, price2: double pointer to asset 2 prices, strike: double pointer to strike price, payoff: double pointer to store payoff, n: number of assets, m: number of time steps
// bounds: price1 and price2 must be at least n*m elements long, strike and payoff must be at least n elements long
// launch: gridDim.x * blockDim.x should equal n, and gridDim.y * blockDim.y should equal m

extern "C" __global__ void kernel_entry(const double* price1, const double* price2, const double* strike, double* payoff, int n, int m) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    for (int t = 0; t < m; ++t) {
        long long global_idx = t * n + idx;
        __shared__ double diff[32];
        int tid = threadIdx.x;
        diff[tid] = price1[global_idx] - price2[global_idx];

        if (tid == 0) {
            double spread = diff[0];
            payoff[idx] = max(0.0, strike[idx] - spread);
        }
        __syncthreads(); // Moved here to introduce the race
    }
}
