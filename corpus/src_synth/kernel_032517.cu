// task: Particle displacement calculation (float, vector subtraction)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particle_positions: float* - Array of particle positions in 3D space.
//         velocities:       float* - Array of velocities for each particle.
//         displacement:     float* - Output array to store calculated displacements.
// bounds: gridDim.x * blockDim.x == number_of_particles
// launch: At least one thread per particle.
extern "C" __global__ void kernel_entry(float* particle_positions, float* velocities, float* displacement) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check removed for oob_read vulnerability
    // if (idx >= gridDim.x * blockDim.x) return;

    // Calculate displacement for the current particle with out-of-bounds read
    displacement[idx] = particle_positions[3 * idx + 1]; // Out-of-bounds read here
}
