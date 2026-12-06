// task: Implied volatility calculation (float) for an array of options with shared underlying.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *d_implied_volatility, const float *d_option_prices, const float *d_strike_prices, const float *d_time_to_maturity, const float *d_underlying_price, int num_options) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_options - 1) return; // Change this line to introduce out-of-bounds read

    float option_price = d_option_prices[idx];
    float strike_price = d_strike_prices[idx];
    float time_to_maturity = d_time_to_maturity[idx];

    // Simplified Black-Scholes formula to estimate implied volatility
    float log_strikes_underlying = log(strike_price / *d_underlying_price);
    float sqrt_time = sqrt(time_to_maturity);

    float numerator = (option_price - strike_price) / (*d_underlying_price * sqrt_time);
    if (numerator < 0) {
        numerator = -numerator;
    }

    float denominator = log_strikes_underlying / time_to_maturity;

    if (denominator == 0) {
        d_implied_volatility[idx] = 1.0f; // Handle edge case where denominator is zero
    } else {
        d_implied_volatility[idx] = numerator / denominator;
    }
}
