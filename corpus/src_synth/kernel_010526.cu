// task: Binomial tree calculation of Greeks by shifting parameters and re-pricing (finite difference method).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   strikePrice: float, currentStockPrice: float, riskFreeRate: float, dividendYield: float, volatility: float, timeToMaturity: float, numSteps: int, numAssets: int, optionType: char
// bounds: strikePrice > 0, currentStockPrice > 0, riskFreeRate >= 0, dividendYield >= 0, volatility > 0, timeToMaturity > 0, numSteps > 0, numAssets > 0, optionType in {'C', 'P'}
// launch: (numAssets + 255) / 256

extern "C" __global__ void kernel_entry(float *optionPrices, float strikePrice, float currentStockPrice, float riskFreeRate, float dividendYield, float volatility, float timeToMaturity, int numSteps, int numAssets, char optionType) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numAssets) return;

    float dt = timeToMaturity / numSteps;
    float u = exp(volatility * sqrt(dt));
    float d = 1.0f / u;
    float p = (exp((riskFreeRate - dividendYield) * dt) - d) / (u - d);

    for (int step = 0; step < numSteps; ++step) {
        long long posUp = index + step * (numSteps - step + 1);
        long long posDown = index + step * (numSteps - step);
        __syncthreads();
        optionPrices[posUp] = p * optionPrices[posUp] + (1.0f - p) * optionPrices[posDown];
    }

    float payoff;
    if (optionType == 'C') {
        payoff = max(optionPrices[index], strikePrice - currentStockPrice);
    } else {
        payoff = max(strikePrice - currentStockPrice, optionPrices[index]);
    }
    optionPrices[index] = payoff;
}
