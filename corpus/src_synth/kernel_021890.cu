// task: Initialize float population and immediately evaluate fitness in a fused kernel.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   population_size: number of individuals in the population, fitness_func: pointer to the fitness function, individual_size: size of each individual in bytes
// bounds: population_size > 0, fitness_func is a valid pointer, individual_size > 0
// launch: gridDim.x * blockDim.x >= population_size

__device__ float evaluate_fitness(char* individual) {
    // Dummy implementation for demonstration purposes
    return *(float*)individual; // Simplified fitness evaluation
}

extern "C" __global__ void kernel_entry(int population_size, char* population, float* fitnesses, int individual_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= population_size) { // Introduce out-of-bounds read by changing < to <=
        char* individual = &population[idx * individual_size];
        fitnesses[idx] = evaluate_fitness(individual);
    }
}
