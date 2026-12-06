// task: Calculate effective mass of electrons from band structure curvature (double, finite difference)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   double* d_curvature, // Band structure curvature data
// bounds: d_curvature is a 1D array with at least 3 elements
// launch: requires grid size of at least 2 and block size of at least 2

extern "C" __global__ void kernel_entry(double* d_curvature) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx > 0 && idx < gridDim.x * blockDim.x - 1) {
        double curvature_left = d_curvature[idx - 1];
        double curvature_right = d_curvature[idx + 1];
        double curvature_center = d_curvature[idx];

        // Removed __syncthreads() to introduce WAR data race
        double effective_mass = 2.0 * (curvature_left + curvature_right) / (curvature_left - 4.0 * curvature_center + curvature_right);

        d_curvature[idx] = effective_mass;
    }
}
