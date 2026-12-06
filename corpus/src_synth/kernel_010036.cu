// task: Calculate Asian call option payoff (double) using geometric average of path prices.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* options, const double* prices, int num_prices, double strike_price, double risk_free_rate, double dividend_yield, double volatility, double time_to_maturity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_prices) return;

    double sum_log_prices = 0.0;
    for (int i = 0; i <= num_prices; ++i) { // out-of-bounds write here
        sum_log_prices += log(prices[idx * num_prices + i]);
    }

    double geometric_mean = exp(sum_log_prices / num_prices);
    double payoff = fmax(geometric_mean * exp((risk_free_rate - dividend_yield - 0.5 * volatility * volatility) * time_to_maturity) - strike_price, 0.0);

    options[idx] = payoff;
}
