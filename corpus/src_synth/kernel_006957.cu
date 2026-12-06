// task: Compute per-particle pressure components (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   particles: pointer to input particles, each particle has x, y coordinates
// bounds: grid size is known at launch; particles are within grid bounds
// launch: grid size must match number of particles

extern "C" __global__ void kernel_entry(double* particles, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    double x = particles[idx * 2];
    double y = particles[idx * 2 + 1];

    // Example computation: pressure component based on coordinates
    double pressure_x = x * x;
    double pressure_y = y * y;

    // Removed __syncthreads()
    particles[idx * 2] = pressure_x;  // Write phase without barrier
    particles[idx * 2 + 1] = pressure_y;  // Write phase without barrier
}
