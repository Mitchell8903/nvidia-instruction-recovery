// task: Calculate scenario-based portfolio P&L (float, vector dot product)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   prices: float* - Array of asset prices
// bounds: prices is always a non-empty array
// launch: grid stride loop with varying block sizes

__device__ float dotProduct(float* prices, int size) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i <= size; i += blockDim.x) { // Out-of-bounds read introduced here
        sum += prices[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* prices, float* output, int size) {
    float result = dotProduct(prices, size);
    if (threadIdx.x == 0) {
        output[blockIdx.x] = result;
    }
}
