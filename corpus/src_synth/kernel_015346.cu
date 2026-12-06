// task: Update `float` particle types based on interaction history (mergers).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles: pointer to array of float particles, n_particles: number of particles
// bounds: n_particles > 0
// launch: grid-stride loop, blocksize >= 1

__device__ void update_particle(float* particles, int index) {
    // Example operation: multiply particle value by a factor based on its index
    particles[index] *= (index + 1.0f);
}

extern "C" __global__ void kernel_entry(float* particles, int n_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    update_particle(particles, idx); // Removed if condition to allow multiple threads to write
}
