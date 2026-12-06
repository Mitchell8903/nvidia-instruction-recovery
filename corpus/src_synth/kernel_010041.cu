// task: Determine up-and-out put barrier option payoff (double) from full path.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pricePath - pointer to double array containing the stock price path
// bounds: pricePath is a valid pointer to an array of doubles with length >= gridDim.x * blockDim.x
// launch: (gridDim.x, blockDim.x) for full path data

__device__ double clamped(double value, double lowerBound, double upperBound) {
    return max(lowerBound, min(value, upperBound));
}

extern "C" __global__ void kernel_entry(const double* pricePath, double* barrierPayoff, double strikePrice, double upOutLevel, double downOutLevel, int pathLength) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pathLength) return;

    double currentPrice = pricePath[idx];
    bool outOfBounds = false;

    for (int i = 1; i < pathLength; ++i) {
        currentPrice = clamped(pricePath[idx + i], 0.0, 1e9); // Clamp to prevent overflow
        if (currentPrice > upOutLevel || currentPrice < downOutLevel) {
            outOfBounds = true;
            break;
        }
    }

    // Removed the __syncthreads();
    barrierPayoff[idx] = outOfBounds ? 0.0 : max(0.0, strikePrice - currentPrice);
}
