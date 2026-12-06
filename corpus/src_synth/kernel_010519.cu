// task: Calculate Black-Scholes Delta (float) for options where underlying is a future.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   price: float, strike: float, timeToMaturity: float, riskFreeRate: float, volatility: float
// bounds: none
// launch: grid-stride loop with dynamic shared memory allocation

extern "C" __global__ void kernel_entry(float* results, float price, float strike, float timeToMaturity, float riskFreeRate, float volatility) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1024) { // Assuming max threads per block is 1024 for simplicity
        float d1 = (log(price / strike) + (riskFreeRate + 0.5 * volatility * volatility) * timeToMaturity) / (volatility * sqrt(timeToMaturity));
        __syncthreads(); // Remove this barrier to introduce the race condition
        float delta = exp(-d1 * d1 / 2.0f);
        results[idx] = (price / strike) * (delta / (sqrt(2 * M_PI) * volatility));
    }
}
