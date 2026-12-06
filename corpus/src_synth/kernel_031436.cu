// task: Evaluate enthalpy of vaporization for each phase (double, from correlations)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   T - temperature in Kelvin (double)
// bounds: T > 0
// launch: grid-stride loop over phases

__device__ double eval_enthalpy(double T) {
    // Example correlation for enthalpy of vaporization at constant pressure
    return 24.167 * T / (1 - exp(-T / 385.8)) - 24.167 * 300 / (1 - exp(-300 / 385.8));
}

extern "C" __global__ void kernel_entry(double* enthalpies, const double* temperatures, int num_temps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_temps) { // Change to allow out-of-bounds write
        enthalpies[idx] = eval_enthalpy(temperatures[idx]);
    }
}
