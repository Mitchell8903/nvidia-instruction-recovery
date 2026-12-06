// task: Evaluate fitness for float individuals with a dynamic number of objectives.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *individuals - pointer to the array of individuals
// bounds: size_t num_individuals - number of individuals
// bounds: size_t num_objectives - number of objectives per individual, varies between individuals
// launch: (num_individuals + block_size - 1) / block_size blocks of at least block_size threads

__device__ float calculate_fitness(float *individual, size_t num_objectives) {
    float fitness = 0.0f;
    for (size_t i = 0; i < num_objectives; ++i) {
        // Example objective: sum of squares
        fitness += individual[i] * individual[i];
    }
    return fitness;
}

extern "C" __global__ void kernel_entry(float *individuals, float *fitnesses, size_t *num_objectives_per_individual, size_t num_individuals, size_t block_size) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_individuals) return;

    // Bounds check for individual
    if (tid < num_individuals) {
        fitnesses[tid] = calculate_fitness(individuals + tid * block_size, num_objectives_per_individual[tid] + 1); // oob_read vulnerability
    }
}
