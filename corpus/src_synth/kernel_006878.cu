// task: Calculate kinetic energy of all particles (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculate_kinetic_energy(float mass, float velocity) {
    return 0.5f * mass * velocity * velocity;
}

extern "C" __global__ void kernel_entry(int num_particles, const float* masses, const float* velocities, float* kinetic_energies) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_particles) {  // Out-of-bounds write: change '<' to '<='
        kinetic_energies[idx] = calculate_kinetic_energy(masses[idx], velocities[idx]);
    }
}
