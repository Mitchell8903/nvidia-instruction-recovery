// task: Calculate digital put option payoff (double) at maturity.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   strike_price (double), underlying_price (double), payoff (double)
// bounds: strike_price >= 0, underlying_price >= 0
// launch: grid-stride loop

__device__ double calculate_payoff(double strike_price, double underlying_price) {
    return fmax(strike_price - underlying_price, 0.0);
}

extern "C" __global__ void kernel_entry(double* strike_price, double* underlying_price, double* payoff, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Removed the synchronization barrier
        // __syncthreads();
        payoff[idx] = calculate_payoff(strike_price[idx], underlying_price[idx]);
    }
}
