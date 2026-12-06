// task: Black-Scholes Rho calculation (float, vector of options)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   options: float pointer to option prices, time_to_maturity: float, volatility: float, risk_free_rate: float, dividend_yield: float, num_options: int
// bounds: num_options > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* options, float time_to_maturity, float volatility, float risk_free_rate, float dividend_yield, int num_options) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_options) return;

    float option_price = options[idx];
    float rho_value = time_to_maturity * dividend_yield * option_price;

    if (threadIdx.x < 128) {  // Divergent branch
        __syncthreads();
    }

    options[idx] = rho_value;
}
