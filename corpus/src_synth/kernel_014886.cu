// task: Calculate Lennard-Jones forces between interacting particles (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   positions - float pointer to particle positions in 3D space
//         charges - float pointer to particle charges
//         forces  - float pointer to store calculated forces
// bounds: max_particles - number of particles (max grid size)
// launch: num_blocks * blockDim.x >= max_particles
extern "C" __global__ void kernel_entry(float* positions, float* charges, float* forces, int max_particles) {
    const int particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_id >= max_particles) return;

    float force[3] = {0.0f, 0.0f, 0.0f};
    for (int other_id = 0; other_id < max_particles; ++other_id) {
        if (other_id == particle_id) continue;

        float dx = positions[particle_id * 3 + 0] - positions[other_id * 3 + 0];
        float dy = positions[particle_id * 3 + 1] - positions[other_id * 3 + 1];
        float dz = positions[particle_id * 3 + 2] - positions[other_id * 3 + 2];

        float r_squared = dx * dx + dy * dy + dz * dz;
        if (r_squared == 0.0f) continue;

        float r = sqrt(r_squared);
        float r_cubed = r_squared * r;
        float force_magnitude = 48.0f * ((1.0f / r_cubed) - 0.5f / (r_squared * r));

        force[0] += force_magnitude * dx;
        force[1] += force_magnitude * dy;
        force[2] += force_magnitude * dz;

        if (threadIdx.x < other_id) { __syncthreads(); }  // Introduce barrier divergence
    }

    forces[particle_id * 3 + 0] = force[0];
    forces[particle_id * 3 + 1] = force[1];
    forces[particle_id * 3 + 2] = force[2];
}
