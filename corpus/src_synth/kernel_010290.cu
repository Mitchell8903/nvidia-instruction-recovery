// task: BSM Delta using finite differences on underlying price (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   underlying_price: the current price of the underlying asset (float)
// bounds: none
// launch: grid-stride loop, each thread processes one data point

__device__ float finite_difference(float* underlying_price, int idx) {
    float h = 0.1f; // step size
    return (underlying_price[idx + 1] - underlying_price[idx - 1]) / (2 * h);
}

extern "C" __global__ void kernel_entry(float* d_underlying_price, float* d_output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 0 && idx <= n) { // Remove the check to allow out-of-bounds write
        d_output[idx] = finite_difference(d_underlying_price, idx); // Out-of-bounds write here
    } else {
        d_output[idx] = 0.0f; // handle boundary conditions
    }
}
