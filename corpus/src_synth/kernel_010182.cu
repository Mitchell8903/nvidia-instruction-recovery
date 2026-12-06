// task: Compute exponential (float) of log-prices for actual prices.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   price: float* - array of actual prices
// bounds: price has at least gridDim.x * blockDim.x elements
// launch: 1D kernel, no restrictions on block size

__device__ float expf_safe(float x) {
    if (x > 34.05) return 3.40282e+38F; // max float value
    else if (x < -89.0899) return 0.0F;
    else return __expf(x);
}

extern "C" __global__ void kernel_entry(float* price, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds check
    if (idx <= n) price[idx] = expf_safe(price[idx]); // Introduce out-of-bounds write
}
