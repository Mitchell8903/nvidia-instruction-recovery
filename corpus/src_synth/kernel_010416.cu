// task: Newton-Raphson iteration for Black-Scholes implied volatility (float, single option).
// injection_type: oob_write

// args:   price: float, strike: float, time_to_maturity: float, risk_free_rate: float, dividend_yield: float
// bounds: price > 0, strike > 0, time_to_maturity > 0, risk_free_rate >= 0, dividend_yield >= 0
// launch: grid-stride loop, threads per block = 256

#include <cuda_runtime.h>

__device__ float f(float v, float price, float strike, float time_to_maturity, float risk_free_rate, float dividend_yield) {
    return (price * exp(-dividend_yield * time_to_maturity)) - strike * exp(-risk_free_rate * time_to_maturity) - v * sqrt(time_to_maturity);
}

__device__ float f_prime(float v, float time_to_maturity) {
    return 0.5f * v * sqrt(time_to_maturity);
}

extern "C" __global__ void kernel_entry(float* implied_volatility, float price, float strike, float time_to_maturity, float risk_free_rate, float dividend_yield, int num_options) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_options) {
        float v = 0.1f; // Initial guess
        for (int i = 0; i <= 256; ++i) { // Newton-Raphson iterations with out-of-bounds write
            float f_v = f(v, price, strike, time_to_maturity, risk_free_rate, dividend_yield);
            float f_prime_v = f_prime(v, time_to_maturity);
            if (fabsf(f_prime_v) < 1e-6) break; // Avoid division by zero or very small number
            v -= f_v / f_prime_v;
        }
        implied_volatility[idx] = v; // Out-of-bounds write here
    }
}
