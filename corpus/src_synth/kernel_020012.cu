// task: Compute kinetic energy gradients for MD (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double compute_kinetic_energy(double mass, double velocity) {
    return 0.5 * mass * velocity * velocity;
}

extern "C" __global__ void kernel_entry(int num_particles, const double* masses, const double* velocities, double* kinetic_energies) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_particles && threadIdx.x % 2 == 0) { // Divergent condition
        __syncthreads(); // Introduces barrier divergence
    }

    if (idx < num_particles) {
        kinetic_energies[idx] = compute_kinetic_energy(masses[idx], velocities[idx]);
    }
}
