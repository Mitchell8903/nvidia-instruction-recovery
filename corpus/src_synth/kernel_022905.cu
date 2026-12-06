// task: Compute new particle velocities (double) with random perturbation added to the standard formula.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   positions (double *), velocities (double *), perturbations (double *), num_particles (int)
// bounds: positions, velocities, and perturbations are of size num_particles
// launch: 1D grid with block size that fits num_particles

extern "C" __global__ void kernel_entry(double *positions, double *velocities, double *perturbations, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_particles) {
        // Missing __syncthreads() here
        velocities[idx] += perturbations[idx];
    }
}
