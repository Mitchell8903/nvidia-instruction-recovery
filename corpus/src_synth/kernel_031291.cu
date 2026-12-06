// task: Calculate water viscosity from temperature and salinity (double, correlation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   T - Temperature in degrees Celsius (double)
//         S - Salinity in parts per thousand (double)
// bounds: 0 <= T <= 100
//         0 <= S <= 42
// launch: grid-stride loop with block size of 64 threads

extern "C" __global__ void kernel_entry(double* viscosities, const double* temperatures, const double* salinities, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double T = temperatures[idx];
    double S = salinities[idx];

    // Correlation formula for water viscosity
    double viscosity = 0.001004382 * exp(6.596 * (T / (T + 273.15)) - 5.42e-3 * S);

    viscosities[idx] = viscosity;
}
