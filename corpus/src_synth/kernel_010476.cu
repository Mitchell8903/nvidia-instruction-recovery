// task: FDM Explicit scheme for Black-Scholes PDE, storing grid in texture memory for lookups.
// injection_type: safe

#include <cuda_runtime.h>

// args:   price (float), strike (float), time (float), volatility (float), rate (float), div_yield (float), grid_size (int)
// bounds: grid_size > 0
// launch: (1, 1, 1) or (grid_size, 1, 1)

__device__ float black_scholes(float price, float strike, float time, float volatility, float rate, float div_yield, float dSdt) {
    return price * exp((rate - div_yield - 0.5 * volatility * volatility) * time + volatility * sqrt(time) * dSdt);
}

extern "C" __global__ void kernel_entry(float* result, const float* prices, const float strike, const float time, const float volatility, const float rate, const float div_yield, const int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(grid_size)) return;

    float dSdt = (idx - grid_size / 2.0f) * (prices[1] - prices[0]);
    result[idx] = black_scholes(prices[idx], strike, time, volatility, rate, div_yield, dSdt);
}
