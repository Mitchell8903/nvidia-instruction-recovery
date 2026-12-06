// task: Batch price BSM European calls (float) for options requiring dividend yield from global memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_callPricesOut - output array for call prices
//         d_pricesIn    - input array of spot prices
//         d_strikes     - input array of strike prices
//         d_dividends   - input array of dividend yields
//         d_volatilities- input array of volatilities
//         d_times       - input array of times to maturity
//         n             - number of options in the batch
// bounds: all arrays have size n, all inputs are valid floats
// launch: 1 block with gridDim.x threads

__device__ float blackScholesEuropeanCall(float S, float K, float r, float v, float T) {
    float d = (log(S / K) + (r - v * v / 2.0f) * T) / (v * sqrt(T));
    float nd1 = 0.5f * (1.0f + erf(d / sqrt(2.0f)));
    float nd2 = 0.5f * (1.0f + erf((d - v * sqrt(T)) / sqrt(2.0f)));
    return S * nd1 - K * exp(-r * T) * nd2;
}

extern "C" __global__ void kernel_entry(float* d_callPricesOut, const float* d_pricesIn, 
                                       const float* d_strikes, const float* d_dividends, 
                                       const float* d_volatilities, const float* d_times, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Injected oob_read vulnerability
        float S = d_pricesIn[idx];
        float K = d_strikes[idx];
        float r = 0.0f; // Assuming no interest rate for simplicity
        float v = d_volatilities[idx];
        float T = d_times[idx];
        float q = d_dividends[idx];
        float price = blackScholesEuropeanCall(S, K, r + q * T, v, T);
        d_callPricesOut[idx] = price;
    }
}
