// task: FDM for options with discrete dividends (float, adjusted boundary condition).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* prices, float strike, float riskFreeRate, float volatility, float timeToMaturity, float* dividends, int numDividends, int gridX, int gridY) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridX * gridY) return;

    // Boundary conditions
    if (idx == 0 || idx == gridX * gridY - 1) {
        prices[idx] = 0.0f; // Adjusted boundary condition
    } else {
        float timeStep = timeToMaturity / gridY;
        float spatialStep = 1.0f / gridX;

        for (int t = gridY - 2; t >= 0; --t) {
            float discountFactor = exp(-riskFreeRate * timeStep);
            float sigmaSquared = volatility * volatility * timeStep;
            float a = sigmaSquared / (2 * spatialStep * spatialStep);
            float b = riskFreeRate * timeStep - 1.0f / (2 * spatialStep * spatialStep);

            long long nextIdx = idx + gridX;
            for (int i = 0; i < numDividends; ++i) {
                if (idx == static_cast<long long>(dividends[i] / spatialStep)) {
                    prices[idx] = max(prices[idx], strike - prices[nextIdx]);
                }
            }

            float c = sigmaSquared / (2 * spatialStep * spatialStep);
            prices[idx] = discountFactor * (a * (prices[idx + 1] - 2 * prices[idx] + prices[idx - 1]) + b * prices[idx] + c * (prices[idx + 2] - 2 * prices[idx + 1] + prices[idx]));
        }
    }
}
