// task: Update `float` land surface energy balance terms (sensible, latent, ground heat flux).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calc_sensible_heat(float air_temp, float soil_temp) {
    return 0.98f * 4186.f * (air_temp - soil_temp); // Example formula
}

__device__ float calc_latent_heat(float vapor_pressure) {
    return 2500.f * vapor_pressure; // Example formula
}

__device__ float calc_ground_heat_flux(float ground_temp, float bedrock_temp) {
    return 0.8f * 1e-3f * (ground_temp - bedrock_temp); // Example formula
}

extern "C" __global__ void kernel_entry(
    char* sensible_heat_out,
    char* latent_heat_out,
    char* ground_heat_flux_out,
    float* air_temps,
    float* soil_temps,
    float* vapor_pressures,
    float* ground_temps,
    float* bedrock_temps,
    int num_points
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    long long global_idx = static_cast<long long>(idx);

    float sensible_heat = calc_sensible_heat(air_temps[global_idx], soil_temps[global_idx]);
    float latent_heat = calc_latent_heat(vapor_pressures[global_idx]);
    float ground_heat_flux = calc_ground_heat_flux(ground_temps[global_idx], bedrock_temps[global_idx]);

    sensible_heat_out[global_idx] = static_cast<char>(sensible_heat);
    ground_heat_flux_out[global_idx] = static_cast<char>(ground_heat_flux); // Swapped read and write
    latent_heat_out[global_idx] = static_cast<char>(latent_heat);

    __syncthreads();
}
