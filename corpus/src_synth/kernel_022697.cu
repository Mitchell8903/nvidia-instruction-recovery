// task: Evaluate weighted sum multi-objective fitness (float) for all particles.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   particles: float*, weights: float*, fitnesses: float*, num_particles: int, num_objectives: int
// bounds: num_particles > 0, num_objectives > 0, particles and weights point to valid memory
// launch: gridDim.x * blockDim.x >= num_particles

extern "C" __global__ void kernel_entry(float* particles, float* weights, float* fitnesses, int num_particles, int num_objectives) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float fitness = 0.0f;
    for (int i = 0; i < num_objectives; ++i) {
        const float particle_value = particles[idx * num_objectives + i]; // Removed __syncthreads()
        const float weight = weights[i];
        fitness += weight * particle_value;
    }
    fitnesses[idx] = fitness;
}
