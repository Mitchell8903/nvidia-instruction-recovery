// task: Replacement strategy: Crowding-based replacement, replacing individual with most similar offspring.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* offspring, char* population, int* distances, int pop_size, int ind_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= pop_size) {
        return;
    }

    int min_dist_idx = -1;
    int min_dist = INT_MAX;

    for (int i = 0; i < pop_size; ++i) {
        if (distances[idx * pop_size + i] < min_dist) {
            min_dist = distances[idx * pop_size + i];
            min_dist_idx = i;
        }
    }

    // Ensure bounds check before accessing shared memory
    if (min_dist_idx >= 0 && min_dist_idx < pop_size) {
        for (int j = 0; j < ind_size; ++j) {
            offspring[idx * ind_size + j] = population[min_dist_idx * ind_size + j];
        }
    }

    // Removed the __syncthreads() to introduce WAR race
}
