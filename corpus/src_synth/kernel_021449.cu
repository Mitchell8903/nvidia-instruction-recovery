// task: Fuse calculation of distances and position updates into a single kernel (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos: positions of particles, vel: velocities of particles, dist: distance matrix
// bounds: 0 <= i < num_particles, 0 <= j < num_particles, 0 <= dim < dimensionality
// launch: 1D grid with size equal to number of particles

extern "C" __global__ void kernel_entry(float* pos, float* vel, float* dist, int num_particles, int dimensionality) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_particles) return;

    for (int j = 0; j < num_particles; ++j) {
        if (i == j) continue;

        float distanceSquared = 0.0f;
        for (int dim = 0; dim < dimensionality; ++dim) {
            int idx_i = i * dimensionality + dim;
            int idx_j = j * dimensionality + dim;
            float diff = pos[idx_i] - pos[idx_j];
            distanceSquared += diff * diff;
        }

        dist[i * num_particles + j] = sqrtf(distanceSquared); // Removed __syncthreads()
    }
}
