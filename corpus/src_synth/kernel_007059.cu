// task: Compute forces from external harmonic restraints (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float compute_force(float particle_position, float restraint_position, float spring_constant) {
    return spring_constant * (particle_position - restraint_position);
}

extern "C" __global__ void kernel_entry(
    const float* particle_positions, 
    const float* restraint_positions, 
    const float* spring_constants, 
    float* forces, 
    int num_particles
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_particles) {
        float force = compute_force(particle_positions[idx], restraint_positions[idx], spring_constants[idx]);
        forces[idx + 1] = force; // Out-of-bounds write: accessing forces[idx + 1]
    }
}
