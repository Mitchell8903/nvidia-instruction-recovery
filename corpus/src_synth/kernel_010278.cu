// task: Calculate Black-Scholes Speed (∂Gamma/∂S) for a batch of options (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   prices: float* - input option prices, strikes: float* - input strike prices, volatilities: float* - input volatility values, time_to_maturitys: float* - input time to maturity values, dividends: float* - input dividend yields, rates: float* - input interest rates
// bounds: prices, strikes, volatilities, time_to_maturitys, dividends, rates must be of the same length and non-empty
// launch: grid stride loop over options, block size can vary but should be large enough to cover all shared memory requirements

__device__ float black_scholes_gamma(float S, float K, float sigma, float t, float r, float q) {
    float d1 = (log(S / K) + (r - q + 0.5 * sigma * sigma) * t) / (sigma * sqrt(t));
    float d2 = d1 - sigma * sqrt(t);
    return exp(-q * t) * d1 / (S * sigma * sqrt(t));
}

extern "C" __global__ void kernel_entry(float* prices, float* strikes, float* volatilities, float* time_to_maturitys, float* dividends, float* rates, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        output[idx] = black_scholes_gamma(prices[idx], strikes[idx], volatilities[idx], time_to_maturitys[idx], dividends[idx], rates[idx]);
    }
}
