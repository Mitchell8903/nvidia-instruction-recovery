// task: Calculate ocean mixed layer depth from `float` density profile using warp-level reduction.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_depths: output array for mixed layer depths, d_densities: input density profile, n_points: number of points in the density profile
// bounds: d_depths and d_densities must be at least n_points long, n_points > 0
// launch: gridDim.x * blockDim.x >= n_points

extern "C" __global__ void kernel_entry(float* d_depths, const float* d_densities, int n_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= n_points) { // Out-of-bounds read: accessing d_densities[n_points]
        float density = d_densities[idx];
        // Example threshold for mixed layer: densities less than 26.5 kg/m^3
        if (density < 26.5f) {
            d_depths[idx] = idx * 10.f; // Assuming each point represents a depth increment of 10 meters
        } else {
            d_depths[idx] = -1.f; // Mark depths where the condition is not met
        }
    }
}
