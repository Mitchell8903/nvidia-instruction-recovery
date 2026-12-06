// task: Monte Carlo Lookback option pricing (float, fixed strike)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* prices, float strike, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Ensure bounds are checked before accessing global memory
    float price = prices[idx];
    if (price < strike) {
        prices[idx] = strike - price;
    } else {
        prices[idx] = 0.0f;
    }
}
