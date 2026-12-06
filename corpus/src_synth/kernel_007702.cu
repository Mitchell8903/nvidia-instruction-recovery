// task: Calculate pressure force for particles interacting with a moving boundary (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles (pointer to float array of particle positions), boundaries (pointer to float array of boundary positions), num_particles (int), boundary_count (int)
// bounds: particles and boundaries are valid arrays of size at least num_particles and boundary_count respectively
// launch: grid-stride loop with one block per boundary and threads per block equal to the number of particles

extern "C" __global__ void kernel_entry(float* particles, float* boundaries, int num_particles, int boundary_count) {
    const int particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_id >= num_particles) return;

    for (int boundary_id = 0; boundary_id <= boundary_count; ++boundary_id) { // Out-of-bounds read here
        float distance = particles[particle_id] - boundaries[boundary_id];
        if (distance < 0.0f) {
            // Apply pressure force
            particles[particle_id] += -0.1f * distance;
        }
    }
}
