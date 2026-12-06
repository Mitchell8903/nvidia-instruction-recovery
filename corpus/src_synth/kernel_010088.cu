// task: Estimate option Greek Vega (float) by averaging two Monte Carlo prices (volatility shift).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   price(float): The current price of the option.
// bounds: price > 0
// launch: grid-stride loop, no dynamic allocation
extern "C" __global__ void kernel_entry(float* d_vega, float price) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Fixed volatility shift values for simplicity
    float vol_shift1 = 0.05f;
    float vol_shift2 = -0.05f;

    // Simulate two different volatilities and compute prices
    float price1 = price * exp(vol_shift1 * sqrt(0.01f)); // Example time step (1 month)
    float price2 = price * exp(vol_shift2 * sqrt(0.01f));

    // Calculate the Vega as the average of the two prices
    float vega = (price1 - price2) / 2 * vol_shift1;

    // Store the result in global memory
    d_vega[idx] = vega;
}
