// task: Compute next step of GBM (float) using current price and pre-generated random numbers.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* next_prices,      // [out] Next step GBM prices
    const float* current_prices, // [in] Current step GBM prices
    const float* drifts,        // [in] Drift coefficients
    const float* volatilities,   // [in] Volatility coefficients
    const float* random_numbers, // [in] Pre-generated random numbers
    int num_paths,             // [in] Number of paths
    float dt                   // [in] Time step
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_paths) return;

    __shared__ float s_random_number;
    if (threadIdx.x == 0) {
        s_random_number = random_numbers[idx];
    }
    __syncthreads();

    next_prices[idx] = current_prices[idx] * exp(drifts[idx] * dt + volatilities[idx] * sqrt(dt) * s_random_number);
}
