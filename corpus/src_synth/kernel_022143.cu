// task: Select parents using a greedy approach, picking the globally best individual repeatedly.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   population (char*): pointer to the population data
// bounds: population size is a power of 2 and within [16, 1024]
// launch: grid stride loop with blockDim.x = 32

__device__ float evaluate(char* population, int index) {
    // Simulated evaluation function (replace with actual)
    return population[index] * 0.5f;
}

extern "C" __global__ void kernel_entry(char* population, int population_size) {
    __shared__ char shared_population[32];
    __shared__ float shared_scores[32];

    int global_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_index >= population_size) return;

    // Load data into shared memory
    shared_population[threadIdx.x] = population[global_index];
    shared_scores[threadIdx.x] = evaluate(population, global_index);

    __syncthreads();

    // Greedy selection within the block
    for (int i = blockDim.x / 2; i > 0; i /= 2) {
        if (threadIdx.x < i && shared_scores[threadIdx.x] > shared_scores[threadIdx.x + i]) {
            shared_population[threadIdx.x] = shared_population[threadIdx.x + i];
            shared_scores[threadIdx.x] = shared_scores[threadIdx.x + i];
        }
        __syncthreads();
    }

    // Write the best parent back to global memory
    population[global_index] = shared_population[0];  // Removed the if (threadIdx.x == 0) guard
}
