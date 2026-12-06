// task: Black-Scholes Gamma calculation (float, vector of options)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   stock_price, strike_price, time_to_maturity, risk_free_rate, volatility, num_options
// bounds: num_options > 0
// launch: grid stride loop; block size must be at least 1
extern "C" __global__ void kernel_entry(float* stock_price, float* strike_price, float* time_to_maturity, float* risk_free_rate, float* volatility, float* gamma, int num_options) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_options) return;

    float S = stock_price[idx];
    float K = strike_price[idx];
    float T = time_to_maturity[idx];
    float r = risk_free_rate[idx];
    float v = volatility[idx];

    float sqrt_T = sqrt(T);
    float d1 = (log(S / K) + (r + 0.5 * v * v) * T) / (v * sqrt_T); // Removed __syncthreads()
    float d2 = d1 - v * sqrt_T;

    float N_prime_d1 = exp(-0.5 * d1 * d1) / sqrt(2.0f * M_PI);

    gamma[idx] = N_prime_d1 / (S * v * sqrt_T); // Removed __syncthreads()
}
