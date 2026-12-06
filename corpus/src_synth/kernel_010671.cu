// task: Binomial tree pricing (American Put, float) with high precision (e.g., `long double` internally).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* prices, float strike, float riskFreeRate, float volatility, int steps, int optionType) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long idx = bid * blockDim.x + tid;

    if (idx >= steps) return;

    __shared__ float sharedPrices[256];
    sharedPrices[tid] = prices[idx];
    __syncthreads();

    for (int i = 1; i <= steps - idx; ++i) { // Change '<' to '<='
        long long nextIdx = idx + i;
        if (nextIdx >= steps) break;

        float up = sharedPrices[tid] * expf(volatility * sqrtf(i / (float)(steps - idx)));
        float down = sharedPrices[tid] * expf(-volatility * sqrtf(i / (float)(steps - idx)));

        float callPrice = fmaxf(strike - up, 0.0f);
        float putPrice = fmaxf(down - strike, 0.0f);

        if (optionType == 1) { // American Put
            sharedPrices[tid] = expm1f(-riskFreeRate * sqrtf(i / (float)(steps - idx))) * (putPrice * 0.5f + callPrice * 0.5f);
        } else {
            sharedPrices[tid] = down;
        }
    }

    prices[idx] = sharedPrices[tid];
}
