// task: Initialize int population with uniform random values.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void init_population(int* population, const int size, const int min_val, const int max_val) {
    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    // Generate a uniform random value between min_val and max_val
    int range = max_val - min_val + 1;
    unsigned int seed = tid ^ (blockIdx.x + gridDim.x * blockDim.x);
    int rand_val = seed % range + min_val;

    population[tid] = rand_val; // Remove __syncthreads() here or swap this line with the following one
}

extern "C" __global__ void kernel_entry(int* population, const int size, const int min_val, const int max_val) {
    init_population(population, size, min_val, max_val);
}
