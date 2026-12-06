// task: Determine `double` atmospheric turbulent heat flux at surface.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   T0: double - temperature at ground level (K)
//        dH: double - height of measurement (m)
//        u:  double - wind speed (m/s)
//        L:  double - mixing length (m)
// bounds: T0, dH, u, L >= 0
// launch: grid-stride loop, one thread per point

__device__ double turbulent_heat_flux(double T0, double dH, double u, double L) {
    const double Cp = 1005.7; // specific heat capacity of air at constant pressure (J/kg/K)
    const double rho = 1.225;  // density of air at sea level (kg/m^3)
    const double sigma = 5.67e-8; // Stefan-Boltzmann constant (W/m^2/K^4)

    double N = u / L; // turbulence intensity
    double T1 = T0 * exp(-dH / L); // temperature at height dH

    double Q_turbulent = 0.35 * Cp * rho * N * (T1 - T0);
    return Q_turbulent;
}

extern "C" __global__ void kernel_entry(double* results, const double* T0s, const double* dHs, const double* us, const double* Ls, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < static_cast<long long>(count)) {
        double Q_turbulent = turbulent_heat_flux(T0s[idx], dHs[idx], us[idx], Ls[idx]);
        results[idx] = Q_turbulent; // Removed __syncthreads() here
    }
}
