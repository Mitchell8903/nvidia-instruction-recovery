// task: Calculate European Put option payoff (float, K-S)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* prices, float K, float S, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= N) return;  // Injected out-of-bounds read vulnerability

    float payoff = max(K - prices[idx], 0.0f);
    prices[idx] = payoff;
}
