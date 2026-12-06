// task: Calculate Asian call option payoff (float) using arithmetic average of path prices.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float calculatePayoff(float* prices, int numPrices) {
    float sum = 0.0f;
    for (int i = 0; i < numPrices; ++i) {
        sum += prices[i];
    }
    return (sum / numPrices - 100.0f > 0) ? (sum / numPrices - 100.0f) : 0.0f;
}

extern "C" __global__ void kernel_entry(float* prices, int numPrices, float* result) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < numPrices) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        result[tid] = calculatePayoff(prices + tid, numPrices);
    }
}
