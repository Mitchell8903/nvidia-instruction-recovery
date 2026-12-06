// task: Select parents for crossover using tournament selection (K=2) on int8 fitness values.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   population_size: total number of individuals in the population
//         fitness:     pointer to the fitness values of each individual, int8_t type
// bounds: population_size is a power of 2; fitness array size matches population_size
// launch: gridDim.x = (population_size + blockDim.x - 1) / blockDim.x; 
//         blockDim.x must be a power of 2 and <= population_size

__device__ int8_t max_of_two(int8_t a, int8_t b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(int32_t population_size, const int8_t* fitness, int32_t* parents) {
    int32_t idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx >= population_size) return;

    int32_t competitor_idx = idx ^ 1; // K=2 tournament
    int8_t winner_fitness = max_of_two(fitness[idx], fitness[competitor_idx]);

    parents[idx] = winner_fitness == fitness[idx]; // Removed atomicAdd and guard, causing WAW race
}
