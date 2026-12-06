// task: Implied volatility calculation for options with dividend yield (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* call_prices, double* put_prices,
                                       double* implied_volatilities, int num_options,
                                       double spot_price, double risk_free_rate,
                                       double dividend_yield, double time_to_maturity) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_options) return;

    // Bounds checks
    if (call_prices[idx] < 0 || put_prices[idx] < 0 ||
        risk_free_rate <= -1 || dividend_yield < 0 ||
        time_to_maturity < 0) {
        return;
    }

    double T = time_to_maturity;
    double S = spot_price;
    double K = call_prices[idx];
    double D = dividend_yield * S * T;

    double sig_hat = 0.5 * (call_prices[idx] - put_prices[idx]) / (S * T);
    double r_minus_d = risk_free_rate - dividend_yield;
    double d1 = (log(S / K) + r_minus_d * T + 0.5 * sig_hat * sig_hat * T) / (sig_hat * sqrt(T));
    double d2 = d1 - sig_hat * sqrt(T);

    // Removed __syncthreads() to introduce race
    implied_volatilities[idx] = sig_hat * sqrt(T);
}
