// task: Calculate and store fluid volume fraction per grid cell (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   fluid_vol_frac: output array for fluid volume fractions (out)
// bounds: fluid_vol_frac must have at least 1 element
// launch: block size should be a multiple of grid size

__device__ float calculate_volume_fraction(float density, float max_density) {
    return fminf(density / max_density, 1.0f);
}

extern "C" __global__ void kernel_entry(float* fluid_vol_frac, float* densities, float max_density, int num_cells) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_cells) return;

    // Introduce WAR data race by removing the synchronization barrier
    fluid_vol_frac[idx] = calculate_volume_fraction(densities[idx], max_density);
    __syncthreads(); // Original synchronization barrier is removed
}
