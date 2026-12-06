// task: Compute `float` sensible heat flux over land using Monin-Obukhov similarity theory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   T_air (K), u (m/s), z (m), z_0m (m), H (J/kg/K)
// bounds: N/A, all inputs are valid floats
// launch: 1 block per grid element

__device__ float compute_stability_parameter(float T_air, float u, float z, float z_0m, float H) {
    float numerator = u * z / z_0m;
    float denominator = sqrt(H * (T_air - 273.15f));
    return fmaxf(0.0f, numerator / denominator);
}

__device__ float calculate_flux(float T_air, float u, float z, float z_0m, float H) {
    float L = compute_stability_parameter(T_air, u, z, z_0m, H);
    if (L < 1e-6f) {
        return u * (T_air - 273.15f) / z;
    } else {
        float C_d = 0.4f; // Drag coefficient
        float C_b = 0.1f; // Bulk transfer coefficient for sensible heat
        float T_star = log(L / C_d) * sqrt(1.0f + (C_b * u * z_0m / H));
        return C_b * u * (T_air - 273.15f) / L;
    }
}

extern "C" __global__ void kernel_entry(float* T_air, float* u, float* z, float* z_0m, float* H, float* flux_out, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    flux_out[idx] = calculate_flux(T_air[idx], u[idx], z[idx], z_0m[idx], H[idx]);
}
