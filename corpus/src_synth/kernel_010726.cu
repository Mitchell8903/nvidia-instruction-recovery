// task: Binomial tree pricing (European Call, float) for options on foreign exchange.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   spotPrice (float), strikePrice (float), riskFreeRate (float), dividendYield (float), volatility (float), timeToMaturity (float), numSteps (int), *optionValues (float*)
// bounds: spotPrice > 0, strikePrice > 0, riskFreeRate >= 0, dividendYield >= 0, volatility > 0, timeToMaturity > 0, numSteps > 0
// launch: gridDim.x * blockDim.x == numSteps + 1

extern "C" __global__ void kernel_entry(float spotPrice, float strikePrice, float riskFreeRate, float dividendYield, float volatility, float timeToMaturity, int numSteps, float* optionValues) {
    int step = blockIdx.x;
    if (step >= numSteps + 1) return;

    long long idx = step * blockDim.x + threadIdx.x;
    if (idx >= numSteps + 1) return;

    float dt = timeToMaturity / numSteps;
    float discountFactor = exp(-riskFreeRate * dt);
    float up = exp(volatility * sqrt(dt));
    float down = 1.0f / up;
    float riskNeutralProb = (exp((riskFreeRate - dividendYield) * dt) - down) / (up - down);

    if (step == numSteps) {
        optionValues[idx] = max(spotPrice * pow(up, idx) - strikePrice, 0.0f);
    } else {
        __shared__ float sharedOptionValues[256];
        int s_idx = threadIdx.x;
        sharedOptionValues[s_idx] = optionValues[idx];
        __syncthreads();

        if (s_idx == 0) {
            sharedOptionValues[s_idx + 1] = riskNeutralProb * (sharedOptionValues[s_idx] + sharedOptionValues[s_idx + 2]); // Out-of-bounds read here
        }
        __syncthreads();

        optionValues[idx] = sharedOptionValues[s_idx];
    }
}
