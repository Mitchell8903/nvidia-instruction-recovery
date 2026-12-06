// task: FDM explicit scheme for a batch of 1D options, each with a different dividend yield (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   option_prices: input array of option prices (float), n_options: number of options (int), dividend_yields: input array of dividend yields (float)
// bounds: option_prices and dividend_yields must be properly allocated and accessible on the device, n_options > 0
// launch: gridDim.x * blockDim.x >= n_options

__device__ float calculate_discount_factor(float yield, float dt) {
    return exp(-yield * dt);
}

extern "C" __global__ void kernel_entry(float* option_prices, int n_options, const float* dividend_yields, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_options) return;

    // Introduce out-of-bounds read by shifting the index
    float yield = dividend_yields[idx + 1]; // Out-of-bounds access here

    float discount_factor = calculate_discount_factor(yield, dt);
    option_prices[idx] *= discount_factor;

    __syncthreads();
}
