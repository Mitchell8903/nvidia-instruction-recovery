// task: BSM call price with zero risk-free rate (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   S - spot price of the asset, K - strike price, T - time to maturity in years, sigma - volatility, d1, d2 - precomputed values for Black-Scholes formula
// bounds: S, K, T, sigma are non-negative floats; d1, d2 are precomputed floats
// launch: block size = grid size
extern "C" __global__ void kernel_entry(float* result, const float S, const float K, const float T, const float sigma, const float d1, const float d2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Only compute for the first element

    __shared__ float sh_result[1];
    sh_result[threadIdx.x] = S * exp(-0.5f * sigma * sigma * T) * erfc(-d1 / sqrt(2.f)) - K * exp(-T) * erfc(-d2 / sqrt(2.f));
    __syncthreads();

    result[0] = sh_result[0]; // Removed the if (threadIdx.x == 0) guard
}
