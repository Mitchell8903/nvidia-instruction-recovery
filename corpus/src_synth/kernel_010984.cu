// task: Monte Carlo simulation for pension fund liabilities (double, mortality rates, asset returns)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   N - number of simulations, M - number of time steps, dt - time step size, r - asset return rate, mu - mortality rate
// bounds: N > 0, M > 0, dt > 0, r is a double representing the annualized asset return rate, mu is a double representing the annualized mortality rate
// launch: grid-stride loop with block size (16, 32)

extern "C" __global__ void kernel_entry(int N, int M, double dt, double r, const double* mortality_rates, const double* asset_returns, double* liabilities) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    long long sim_idx = static_cast<long long>(idx) * M;
    liabilities[sim_idx] = 1.0; // Initial value of the pension fund

    for (int t = 1; t < M; ++t, ++sim_idx) {
        double mortality_rate = mortality_rates[t];
        double asset_return = asset_returns[t];

        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

        double survival_prob = exp(-mortality_rate * dt);
        double growth_factor = exp(asset_return * dt);

        liabilities[sim_idx] = survival_prob * liabilities[sim_idx - M] * growth_factor;
    }
}
