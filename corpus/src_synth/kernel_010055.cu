// task: Calculate American put option payoff (double) at specific early exercise point, given asset price.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   price: current asset price (float)
// bounds: price is non-negative
// launch: none

__device__ double calculate_payoff(double strike_price, double price) {
    if (price <= strike_price) {
        return strike_price - price;
    } else {
        return 0.0;
    }
}

extern "C" __global__ void kernel_entry(const float* prices, float strike_price, float* payoffs, int num_prices) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_prices) {  // Intentional out-of-bounds read vulnerability
        payoffs[idx] = static_cast<float>(calculate_payoff(strike_price, static_cast<double>(prices[idx])));
    }
}
