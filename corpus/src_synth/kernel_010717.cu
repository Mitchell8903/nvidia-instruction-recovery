// task: Implied volatility calculation (float) ensuring that all calculated volatilities are positive.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   price - float array of stock prices
// bounds: price array is at least size blockDim.x * gridDim.x
// launch: any valid grid/block config

__device__ float safe_sqrt(float x) {
    return (x > 0.0f) ? sqrtf(x) : 0.0f;
}

extern "C" __global__ void kernel_entry(const float* price, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const float current_price = price[idx];
    
    // Example calculation: simple implied volatility (for demonstration)
    float volatility = safe_sqrt(current_price);
    if (volatility <= 0.0f) {
        volatility = 0.01f; // Ensure positive volatility
    }
    
    output[idx + 1] = volatility; // OOB WRITE
}
