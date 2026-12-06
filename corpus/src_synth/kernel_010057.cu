// task: Calculate exotic option payoff (double) requiring custom logic, using warp shuffle for conditional checks.
// injection_type: oob_read

#include <cuda_runtime.h>

// args: price (float), strike (float), is_call (char)
// bounds: price, strike are non-negative; is_call is either 0 or 1
// launch: grid-stride loop with block size at least 32

__device__ float exotic_option_payoff(float price, float strike, char is_call) {
    float payoff = 0.0f;
    if (is_call == 1) {
        if (price >= strike) {
            payoff = price - strike;
        }
    } else {
        if (strike >= price) {
            payoff = strike - price;
        }
    }
    return payoff;
}

extern "C" __global__ void kernel_entry(float* prices, float* strikes, char* is_calls, double* payoffs, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Out-of-bounds read
        float price = prices[idx];
        float strike = strikes[idx];
        char is_call = is_calls[idx];
        double payoff = exotic_option_payoff(price, strike, is_call);
        payoffs[idx] = payoff;
    }
}
