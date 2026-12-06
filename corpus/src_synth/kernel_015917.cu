// task: Compute sensible heat flux from surface temperature difference (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *surface_temp_diff - pointer to array of surface temperature differences
// bounds: surface_temp_diff is allocated and accessible, size > 0
// launch: grid-stride loop with each thread processing one element

extern "C" __global__ void kernel_entry(float *surface_temp_diff, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Example computation: sensible heat flux formula (simplified)
    float sensible_heat_flux = surface_temp_diff[idx] * 0.1f; // Assuming a constant factor

    // Store the result back to global memory
    surface_temp_diff[idx + 1] = sensible_heat_flux; // Out-of-bounds write
}
