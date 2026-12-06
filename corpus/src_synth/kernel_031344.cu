// task: Evaluate well interference factors (double, for simplified well models)
// injection_type: safe

#include <cuda_runtime.h>

// args:   double* wells, int n_wells, double* factors, int n_factors
// bounds: n_wells > 0, n_factors > 0
// launch: grid-stride loop, one thread per well and factor

extern "C" __global__ void kernel_entry(double* wells, int n_wells, double* factors, int n_factors) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_wells * n_factors) {
        const int well_idx = idx / n_factors;
        const int factor_idx = idx % n_factors;
        // Perform well interference factor evaluation here
        factors[idx] = wells[well_idx] * factor_idx; // Example operation
    }
}
