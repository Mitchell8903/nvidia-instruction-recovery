// task: Calculate Black-Scholes Volga (float) for an array of options.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* prices, 
    float* volga_values, 
    int num_options)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_options) {
        return;
    }

    // Black-Scholes Volga calculation
    // Simplified version for demonstration
    float price = prices[idx];
    __syncthreads(); // Remove this barrier to introduce WAR
    float volga_value = price * 0.1f; // Placeholder calculation

    volga_values[idx] = volga_value;
}
