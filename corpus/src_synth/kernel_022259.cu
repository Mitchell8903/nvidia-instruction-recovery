// task: Replacement strategy: Elitism, keeping the best individual from previous generation.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   population: array of individuals, fitness: array of fitness values, size: number of individuals
// bounds: population and fitness are at least 'size' elements long, index is a valid individual index
// launch: one block per thread (single-threaded)
extern "C" __global__ void kernel_entry(char* population, float* fitness, int size, int index) {
    if (index < 0 || index >= size) return; // Bounds check

    // Assuming each individual is a single byte for simplicity
    char bestIndividual = population[0];
    float bestFitness = fitness[0];

    for (int i = 1; i < size; ++i) {
        if (fitness[i] > bestFitness) {
            __syncthreads(); // Add synchronization barrier here
            bestFitness = fitness[i];
            bestIndividual = population[i];
        }
    }

    population[index] = bestIndividual;
}
