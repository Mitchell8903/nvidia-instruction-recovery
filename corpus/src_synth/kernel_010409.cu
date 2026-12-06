// task: FDM implicit scheme (coefficient setup only) for options with time-dependent interest rates.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_coeffs    - output array to store coefficients
//         d_prices    - input array of option prices
//         d_rates     - input array of interest rates
//         n           - number of price points
//         m           - number of time steps
// bounds: 0 <= i < n, 0 <= j < m
// launch: (n+1) x (m+1)

extern "C" __global__ void kernel_entry(float* d_coeffs, const float* d_prices, const float* d_rates, int n, int m) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        for (int j = 0; j <= m; ++j) {
            int coeff_idx = (j + 1) * (n + 1) + idx;
            d_coeffs[coeff_idx] = d_prices[idx] * exp(-d_rates[j] * j); // Removed __syncthreads()
        }
    }
}
