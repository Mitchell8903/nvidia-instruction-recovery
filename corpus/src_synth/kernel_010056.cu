// task: Calculate exotic option payoff (float) requiring custom logic, storing intermediate values in shared memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   price: float - current stock price
//         strike: float - strike price of the option
//         time_to_maturity: float - time to maturity in years
// bounds: 0 <= price, strike, time_to_maturity < max_float
// launch: gridDim.x * blockDim.x >= number_of_options

extern "C" __global__ void kernel_entry(float* prices, float* strikes, float* payoffs, float risk_free_rate, float volatility) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ float shared_prices[256];
    __shared__ float shared_strikes[256];

    shared_prices[threadIdx.x] = prices[idx];
    shared_strikes[threadIdx.x] = strikes[idx];
    __syncthreads();

    float price = shared_prices[threadIdx.x];
    float strike = shared_strikes[threadIdx.x];
    float time_to_maturity = 1.0f; // Assuming all options have the same maturity for simplicity

    float payoff;
    if (price > strike) {
        payoff = (price - strike) * exp(-risk_free_rate * time_to_maturity);
    } else {
        payoff = 0.0f;
    }

    payoffs[idx + 1] = payoff; // OUT-OF-BOUNDS WRITE
}
