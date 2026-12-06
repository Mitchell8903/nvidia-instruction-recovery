// task: Compute `double` atmospheric temperature tendency from latent heat release.
// injection_type: safe

#include <cuda_runtime.h>

// args:   T_in [input temperature in Celsius]
// bounds: 0 <= T_in <= 100
// launch: grid-stride loop, varying block sizes

__device__ double latent_heat_release(double T) {
    const double L = 2.5e6; // Latent heat of vaporization in J/kg
    const double Cp = 1004; // Specific heat capacity of air at constant pressure in J/(kg·K)
    const double R = 287;   // Gas constant for dry air in J/(kg·K)
    return (L * T) / (Cp * (T + R));
}

extern "C" __global__ void kernel_entry(double* T_out, const double* T_in, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double T = T_in[idx];
        T_out[idx] = latent_heat_release(T);
    }
}
