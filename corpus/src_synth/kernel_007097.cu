// task: Calculate the local density around each particle (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles - float array of particle positions
// bounds: grid size is known and fixed, particles are within bounds
// launch: 1D grid with block size N

extern "C" __global__ void kernel_entry(float* particles, float* densities, float cell_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_particles = gridDim.x * blockDim.x;

    if (idx >= num_particles) return;

    long long local_density = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int neighbor_idx = idx + i + num_particles * j;
            if (neighbor_idx < 0 || neighbor_idx >= num_particles) continue;

            float distance = particles[neighbor_idx] - particles[idx];
            if (distance > cell_size) break;

            local_density++;
        }
    }

    densities[idx] = local_density; // Non-atomic write instead of atomicCAS
}
