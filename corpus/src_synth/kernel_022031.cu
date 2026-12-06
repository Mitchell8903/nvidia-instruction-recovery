// task: Initialize float population with uniform random values, storing in texture memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   population - float* to store the population, seed - unsigned int for random seed, population_size - int number of elements in the population
// bounds: population_size > 0, seed is a valid unsigned int
// launch: grid-stride loop over the population size

extern "C" __global__ void kernel_entry(float* population, unsigned int seed, int population_size) {
    __shared__ unsigned int shared_seed[32];
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < population_size) {
        // Initialize shared seed
        if (threadIdx.x == 0) {
            shared_seed[threadIdx.x] = seed;
        }
        
        unsigned int local_seed = shared_seed[0];
        // Generate random float in [0, 1)
        float rand_float = ((local_seed * 1664525 + 1013904223) >> 17) / 1.0f;
        
        population[idx] = rand_float;
    }
}
