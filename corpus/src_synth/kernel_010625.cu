// task: Calculate Black-Scholes Zomma (float) for an array of options.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   stockPrice: float, strikePrice: float, timeToMaturity: float, riskFreeRate: float, volatility: float
// bounds: grid.x > 0, block.x > 0, grid.y * blockDim.y >= number of options
// launch: number of blocks = ceil(number of options / (blockDim.x * blockDim.y))

__device__ float blackScholesZomma(float stockPrice, float strikePrice, float timeToMaturity, float riskFreeRate, float volatility) {
    const float sqrtTime = sqrtf(timeToMaturity);
    const float d1 = (logf(stockPrice / strikePrice) + (riskFreeRate + 0.5 * volatility * volatility) * timeToMaturity) / (volatility * sqrtTime);
    const float d2 = d1 - volatility * sqrtTime;
    const float NprimeD1 = exp(-0.5 * d1 * d1) / sqrtf(2 * M_PI);
    const float NprimeD2 = NprimeD1;
    const float NDFN = 0.5 * (exp(-0.5 * d1 * d1) + exp(-0.5 * d2 * d2));
    const float NDFNN = 1 - NDFN;

    return stockPrice * sqrtTime * NprimeD2 / (volatility * volatility);
}

extern "C" __global__ void kernel_entry(float* output, float* stockPrices, float* strikePrices, float* timeToMaturities, float* riskFreeRates, float* volatilities, int optionsCount) {
    const int index = blockIdx.y * blockDim.x + threadIdx.x;
    if (index < optionsCount) {
        float result = blackScholesZomma(stockPrices[index], strikePrices[index], timeToMaturities[index], riskFreeRates[index], volatilities[index]);
        // Removed __syncthreads() to introduce race
        output[index] = result; // Race condition here
    }
}
