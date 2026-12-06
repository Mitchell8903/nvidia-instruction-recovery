// task: Compute `double` bulk viscosity for SPH particles.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double compute_viscosity(float density_i, float pressure_i) {
    // Simple model for bulk viscosity
    return 0.5 * (double)density_i * (double)pressure_i;
}

extern "C" __global__ void kernel_entry(const float *density, const float *pressure, double *viscosity, int numParticles) {
    int i = blockIdx.x;

    if (i <= numParticles) { // Vulnerability: out-of-bounds read
        viscosity[i] = compute_viscosity(density[i], pressure[i]);
    }
}
