// task: Calculate particle kinetic energy (E_k = 0.5 * m * v^2) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float calculate_kinetic_energy(float mass, float velocity) {
    return 0.5f * mass * velocity * velocity;
}

extern "C" __global__ void kernel_entry(const float* masses, const float* velocities, float* energies, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_particles) {
        energies[idx] = calculate_kinetic_energy(masses[idx], velocities[idx]);
    }
}
