// task: Binomial tree pricing for a batch of options with varying strikes (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_prices: output prices of the options, h_strikes: input strikes of the options, n_options: number of options
// bounds: n_options > 0
// launch: n_blocks = (n_options + block_size - 1) / block_size
extern "C" __global__ void kernel_entry(double* d_prices, const double* h_strikes, int n_options) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_options) return;

    // Binomial tree pricing formula for a single option with strike k
    double k = h_strikes[idx];
    __syncthreads(); // Remove this barrier to introduce WAR data race
    double price = 0.5 * (k + k); // Simplified example, actual binomial pricing would be more complex

    d_prices[idx] = price;
}
