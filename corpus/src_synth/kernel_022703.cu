// task: Initialize particle positions (float) for neighborhood PSO with ring topology.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   n_particles: number of particles
// bounds: 0 <= i < n_particles, 0 <= j < 3
// launch: grid stride loop over all particles

__device__ void init_particle_positions(float* positions, int n_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;

    // Ring topology initialization
    for (int j = 0; j < 3; ++j) {
        positions[idx * 3 + j] = idx + j;  // Removed atomic and guarded write
    }
}

extern "C" __global__ void kernel_entry(float* positions, int n_particles) {
    init_particle_positions(positions, n_particles);
}
