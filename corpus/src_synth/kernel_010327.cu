// task: Initialize MC simulation parameters (spot, strike, etc.) in shared memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   spotPrice (float), strikePrice (float), timeToMaturity (float)
// bounds: None
// launch: Grid stride loop, no bounds checking required

extern "C" __global__ void kernel_entry(float* spotPrice, float* strikePrice, float* timeToMaturity) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float s_spotPrice, s_strikePrice, s_timeToMaturity;

    if (idx == 0) {
        s_spotPrice = *spotPrice;
        s_strikePrice = *strikePrice; // Out-of-bounds read here
        s_timeToMaturity = *timeToMaturity;
    }
    __syncthreads();

    // Use shared memory values here
}
