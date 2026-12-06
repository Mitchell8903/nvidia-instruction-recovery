// task: Compact particle data into a sorted array after grid sorting (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   particles: input array of particles (float), n_particles: number of particles, sorted_particles: output array for sorted particles (float)
// bounds: particles and sorted_particles are at least n_particles long
// launch: grid size should be 1, block size should match or exceed n_particles
extern "C" __global__ void kernel_entry(float* particles, int n_particles, float* sorted_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;

    // Shared memory for one particle
    __shared__ float shared_particle;
    shared_particle = particles[idx];

    // Remove the synchronization barrier
    // __syncthreads();

    // Write to output array
    sorted_particles[idx] = shared_particle;
}
