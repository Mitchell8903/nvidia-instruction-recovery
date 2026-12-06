// task: Calculate `double` atmospheric moist static energy.
// injection_type: safe

#include <cuda_runtime.h>

// args:   T: temperature in Kelvin (char), p: pressure in hPa (short), q: specific humidity in kg/kg (float)
// bounds: 0 <= T <= 350, 850 <= p <= 1050, 0.01 <= q <= 0.3
// launch: 1D grid-stride loop over valid data points

__device__ double moist_static_energy(double T, short p, float q) {
    // Constants for moist static energy calculation
    const double cp = 1005.7; // Specific heat capacity of air at constant pressure (J/kg/K)
    const double Lv = 2500800.0; // Latent heat of vaporization (J/kg)
    const double Rv = 461.5; // Gas constant for water vapor (J/kg/K)

    // Convert temperature from Kelvin to Celsius
    double Tc = T - 273.15;

    // Calculate moist static energy
    double E = cp * T + Lv * q / (Tc + Rv) - p * 9.81 / 100.0;
    return E;
}

extern "C" __global__ void kernel_entry(char* T, short* p, float* q, double* E, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Bounds check
    if (T[idx] < 0 || T[idx] > 350 || p[idx] < 850 || p[idx] > 1050 || q[idx] < 0.01 || q[idx] > 0.3) return;

    // Calculate and store moist static energy
    E[idx] = moist_static_energy(T[idx], p[idx], q[idx]);
}
