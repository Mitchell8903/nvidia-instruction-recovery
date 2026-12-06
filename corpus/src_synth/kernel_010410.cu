// task: FDM pricing for a call option with an explicit finite difference scheme, in-place update.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   stockPrice: float, strikePrice: float, riskFreeRate: float, timeToMaturity: float, volatility: float, gridPointsX: int, gridPointsY: int, dt: float, dx: float, dy: float, *prices: float
// bounds: 0 <= x < gridPointsX, 0 <= y < gridPointsY
// launch: (gridPointsX + 1) / blockDim.x, (gridPointsY + 1) / blockDim.y

extern "C" __global__ void kernel_entry(float stockPrice, float strikePrice, float riskFreeRate, float timeToMaturity, float volatility, int gridPointsX, int gridPointsY, float dt, float dx, float dy, float *prices) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < gridPointsX && y < gridPointsY) {
        float u = stockPrice * exp((riskFreeRate - 0.5 * volatility * volatility) * dt + volatility * dx);
        float d = stockPrice * exp((riskFreeRate - 0.5 * volatility * volatility) * dt - volatility * dx);
        float p = (exp(riskFreeRate * dt) - d) / (u - d);

        if (x == 0) {
            prices[y * gridPointsX + x] = max(prices[y * gridPointsX + x], strikePrice - u * y * dy);
        } else if (x == gridPointsX - 1) {
            prices[y * gridPointsX + x] = max(prices[y * gridPointsX + x], u * y * dy - strikePrice);
        } else {
            float nextPrice = p * prices[(y + 1) * gridPointsX + (x + 1)] + (1.0f - p) * prices[y * gridPointsX + (x + 1)];
            if (threadIdx.x % 2 == 0) {
                __syncthreads();
            }
            prices[y * gridPointsX + x] = max(prices[y * gridPointsX + x], nextPrice);
        }
    }
}
