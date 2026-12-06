// task: Calculate kinetic energy per particle type (float, specific type ID).
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles: input array of particle velocities (float)
//         types:     input array of particle type IDs (int)
//         masses:    input array of particle masses (float)
//         num_particles: number of particles (int)
// bounds: particles, types, and masses are not aliased. num_particles > 0
// launch: grid-stride loop over all particles

extern "C" __global__ void kernel_entry(float* particles, int* types, float* masses, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_particles) {
        int type_id = types[idx];
        float velocity = particles[idx];
        float mass = masses[type_id];

        // Kinetic energy per particle: KE = 0.5 * m * v^2
        float ke_per_particle = 0.5f * mass * velocity * velocity;

        // Store the kinetic energy back to global memory (for simplicity, assuming shared memory is not needed)
        particles[idx] = ke_per_particle;
    }
}
