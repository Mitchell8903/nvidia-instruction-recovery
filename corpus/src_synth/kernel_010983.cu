// task: Monte Carlo simulation for pension fund liabilities (float, mortality rates, asset returns)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   liab: float pointer to pension liabilities
//         mort_rates: float pointer to mortality rates
//         rets: float pointer to asset returns
//         num_liabs: int number of liabilities
//         num_years: int number of years for simulation
// bounds: liab, mort_rates, and rets must be allocated and accessible by all threads
// launch: grid-stride loop over each liability, linear thread mapping

__device__ float calculate_future_value(float liability, float mortality_rate, float asset_return) {
    return liability * expf(-mortality_rate + asset_return);
}

extern "C" __global__ void kernel_entry(float* liab, float* mort_rates, float* rets, int num_liabs, int num_years) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_liabs) return;

    for (int year = 0; year <= num_years; ++year) { // <-- Out-of-bounds read here
        liab[idx] = calculate_future_value(liab[idx], mort_rates[year % num_liabs], rets[year % num_liabs]);
    }
}
