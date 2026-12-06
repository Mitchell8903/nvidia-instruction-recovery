// task: Calculate Lookback put payoff (min path price) for MC (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *prices - array of stock prices at each time step, 
// bounds: 1 <= numSteps <= 1024, numPaths = gridDim.x * blockDim.x
// launch: 1 block per path, numThreads = numSteps + 1 (last thread for min calculation)
extern "C" __global__ void kernel_entry(float *prices) {
    const int pathIndex = blockIdx.x;
    const int stepIndex = threadIdx.x - 1;

    __shared__ float minPrice;
    if (threadIdx.x == 0) {
        minPrice = prices[pathIndex * blockDim.x + stepIndex];
    }
    // Removed __syncthreads()

    for (int s = stepIndex + 1; s < blockDim.x; ++s) {
        if (prices[pathIndex * blockDim.x + s] < minPrice) {
            minPrice = prices[pathIndex * blockDim.x + s];
        }
    }

    __shared__ float payoff;
    if (threadIdx.x == blockDim.x - 1) {
        payoff = fmaxf(0.0f, 100.0f - minPrice);
    }
    // Removed __syncthreads()

    prices[pathIndex * blockDim.x + blockDim.x] = payoff;
}
