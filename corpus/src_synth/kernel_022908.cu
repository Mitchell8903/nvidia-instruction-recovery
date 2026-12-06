// task: Initialize particle positions (float) and velocities (float) concurrently for different particle groups.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particle_count: total number of particles
// bounds: 0 <= i < particle_count
// launch: grid-stride loop, one thread per particle

__device__ void initialize_particle(int idx, float* positions, float* velocities) {
    // if (idx >= particle_count) return; // Removed the bounds check
    positions[idx] = static_cast<float>(idx); // Example initialization
    velocities[idx] = 0.0f; // Example initialization
}

extern "C" __global__ void kernel_entry(int particle_count, float* d_positions, float* d_velocities) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    initialize_particle(idx, d_positions, d_velocities);
}
