// task: Initialize gBest position (float) for each sub-swarm using local bests.
// injection_type: safe

#include <cuda_runtime.h>

// args:   gBest: pointer to global best positions array, local_best: pointer to local best positions array, num_particles: total number of particles, num_dimensions: dimensionality of each particle's position, sub_swarm_size: size of each sub-swarm
// bounds: num_particles is a multiple of blockDim.x * gridDim.x, num_dimensions is a positive integer, sub_swarm_size is a divisor of num_particles
// launch: any valid config for the given num_particles and block sizes

extern "C" __global__ void kernel_entry(float* gBest, float* local_best, int num_particles, int num_dimensions, int sub_swarm_size) {
    long long particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_id < num_particles) {
        for (int dim = 0; dim < num_dimensions; ++dim) {
            gBest[particle_id * num_dimensions + dim] = local_best[particle_id * num_dimensions + dim];
        }
    }
}
