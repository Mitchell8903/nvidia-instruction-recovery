// task: Compute `float` latent heat flux over open ocean using bulk formula.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ output, const float* __restrict__ T_sfc, const float* __restrict__ U_10m, const float* __restrict__ Q_net, int grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    float Tsfc = T_sfc[idx];
    float U10m = U_10m[idx];
    float Qnet = Q_net[idx];

    // Constants
    const float Cp = 1005.7f;  // Specific heat capacity of air at constant pressure (J/kg/K)
    const float Lv = 2.45e6f;   // Latent heat of vaporization of water (J/kg)
    const float R_d = 287.05f;  // Gas constant for dry air (J/kg/K)

    // Bulk formula
    float latent_heat_flux = Cp * Lv / R_d * Tsfc * U10m + Qnet;

    output[idx] = latent_heat_flux;
}
