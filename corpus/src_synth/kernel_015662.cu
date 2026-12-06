// task: Calculate `float` surface albedo based on solar zenith angle and snow cover.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* albedo_out, float solar_zenith_angle, float snow_cover_fraction
// bounds: 0 <= solar_zenith_angle <= pi, 0 <= snow_cover_fraction <= 1
// launch: grid-stride loop

__device__ float calculate_albedo(float solar_zenith_angle, float snow_cover_fraction) {
    // Example formula: albedo = (1 - snow_cover_fraction) * (0.84 * cos(solar_zenith_angle) + 0.16)
    return (1 - snow_cover_fraction) * (0.84f * cosf(solar_zenith_angle) + 0.16f);
}

extern "C" __global__ void kernel_entry(float* albedo_out, float solar_zenith_angle, float snow_cover_fraction) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        albedo_out[idx] = calculate_albedo(solar_zenith_angle, snow_cover_fraction);
    }
}
