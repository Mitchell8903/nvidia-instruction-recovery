// task: Calculate `double` atmospheric density using the ideal gas law.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   T (temperature in Kelvin), P (pressure in Pascal), M (molar mass in kg/mol)
// bounds: T > 0, P > 0, M > 0
// launch: None

__device__ double calculate_density(double T, double P, double M) {
    const double R = 8.314; // Universal gas constant J/(mol·K)
    return (P * M) / (R * T);
}

extern "C" __global__ void kernel_entry(const double* temperatures, const double* pressures, const double* molar_masses, double* densities, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Change to allow out-of-bounds read
        densities[idx] = calculate_density(temperatures[idx], pressures[idx], molar_masses[idx]);
    }
}
