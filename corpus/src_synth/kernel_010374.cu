// task: Binomial tree calculation of Vega by perturbing volatility (float).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* stockPrices, float* vegaValues, float strikePrice, float riskFreeRate, float timeToMaturity, int steps, float volatility) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= steps) return;

    // Shared memory for stock prices
    __shared__ float sharedPrices[256];
    sharedPrices[threadIdx.x] = stockPrices[idx];
    __syncthreads();

    // Compute Vega by perturbing volatility
    float smallDeltaVolatility = 1e-5;
    float vegaPlus = 0.0f, vegaMinus = 0.0f;

    for (int i = 0; i < 2; ++i) {
        float newVolatility = volatility + (i ? smallDeltaVolatility : -smallDeltaVolatility);
        // Binomial tree calculation here using the perturbed volatility
        // Assume a simple up-and-down model for demonstration
        float upFactor = exp(newVolatility * sqrt(timeToMaturity / steps));
        float downFactor = 1.0f / upFactor;
        float probabilityUp = (exp(riskFreeRate * timeToMaturity / steps) - downFactor) / (upFactor - downFactor);

        float futurePriceUp = sharedPrices[0] * upFactor;
        float futurePriceDown = sharedPrices[0] * downFactor;

        vegaPlus += exp(-riskFreeRate * timeToMaturity) * probabilityUp * max(futurePriceUp - strikePrice, 0.0f);
        vegaMinus += exp(-riskFreeRate * timeToMaturity) * (1.0f - probabilityUp) * max(futurePriceDown - strikePrice, 0.0f);
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        vegaValues[idx] = (vegaPlus - vegaMinus) / (2 * smallDeltaVolatility);
    }
}
