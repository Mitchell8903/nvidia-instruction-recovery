// task: Compute kinetic energy correction for quantum effects (double).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ double compute_correction(double mass, double velocity) {
    return 0.5 * mass * velocity * velocity;
}

extern "C" __global__ void kernel_entry(double* d_kinetic, const double* masses, const double* velocities, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_particles) {
        double correction = compute_correction(masses[idx], velocities[idx]);
        atomicAdd(d_kinetic + idx + 1, correction); // OOB write here
    }
}
