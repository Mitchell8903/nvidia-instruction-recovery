// task: Evaluate fitness (float) for particles from different sub-swarms.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* particles, float* fitness, int num_particles, int swarm_size) {
    const long long particle_index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (particle_index >= num_particles) {
        return;
    }

    int subswarm_id = particle_index / swarm_size;
    int local_id = particle_index % swarm_size;

    // Example fitness evaluation: sum of squares
    float fitness_value = 0.0f;
    for (int i = 0; i < swarm_size; ++i) {
        float distance = particles[particle_index * swarm_size + i] - particles[subswarm_id * swarm_size + i];
        fitness_value += distance * distance;
    }

    // Introducing WAW data race
    fitness[particle_index] = fitness_value;  // Remove if (threadIdx.x == 0) guard
}
