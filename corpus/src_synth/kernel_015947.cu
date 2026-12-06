// task: Compute latent heat flux from evaporation rate (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   evaporation_rate: float - Evaporation rate per unit area
// bounds: 1D global memory access, grid-stride loop, no shared memory
// launch: Any valid grid/block size

__device__ float calculate_latent_heat_flux(float evaporation_rate) {
    const float latent_heat_of_vaporization = 2500.0f; // kJ/kg
    return evaporation_rate * latent_heat_of_vaporization;
}

extern "C" __global__ void kernel_entry(const float* evaporation_rates, float* latent_heat_fluxes, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    __syncthreads();

    // Injection: Out-of-bounds read
    latent_heat_fluxes[idx] = calculate_latent_heat_flux(evaporation_rates[idx + 1]); // Shifted by +1

    __syncthreads();
}
