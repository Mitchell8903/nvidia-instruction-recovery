// task: Binomial tree pricing, calculating the early exercise premium (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* premiums, const float* stock_prices, const float* strike_prices, const float* risk_free_rates, const float* dividends, const float* volatilities, int* exercise_flags, int num_steps, int num_paths) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_paths) {
        float premium = 0.0f;
        for (int step = num_steps - 1; step >= 0; --step) {
            const float stock_price = stock_prices[idx * num_steps + step];
            const float strike_price = strike_prices[step];
            const float risk_free_rate = risk_free_rates[step];
            const float dividend = dividends[step];
            const float volatility = volatilities[step];

            if (exercise_flags[step] > 0) {
                premium = max(stock_price - strike_price, 0.0f);
            } else {
                const float dt = 1.0f / num_steps;
                const float drift = risk_free_rate * stock_price - dividend;
                const float diffusion = volatility * sqrt(dt);

                const float up = stock_price * exp(diffusion);
                const float down = stock_price * exp(-diffusion);
                const float pu = 0.5f;
                const float pd = 0.5f;

                premiums[idx] = pu * premiums[idx * num_steps + step + 1] + pd * premiums[idx * num_steps + step + 2];
            }
        }
    }
}
