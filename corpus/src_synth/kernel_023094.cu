// task: Perform discrete PSO position update (int) based on a threshold.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particles: array of particle positions, vel: array of velocities, best_particles: array of best particle positions, thresholds: array of thresholds, num_particles: number of particles, dim: dimension of the problem
// bounds: num_particles > 0, dim > 0
// launch: grid-stride loop over particles, threads per block = 128

extern "C" __global__ void kernel_entry(int* particles, int* vel, int* best_particles, int* thresholds, int num_particles, int dim) {
    const long long particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (particle_id >= num_particles) return;

    for (int d = 0; d < dim; ++d) {
        const long long idx = particle_id * dim + d;
        const int pos = particles[idx];
        const int best_pos = best_particles[idx];
        const int threshold = thresholds[d];

        if (pos > threshold) {
            vel[idx] = -vel[idx];  // Missing __syncthreads() here
            particles[idx] = best_pos;  // Read before write race
        }
    }
}
