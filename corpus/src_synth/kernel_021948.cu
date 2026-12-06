// task: Calculate the number of duplicates in an int population.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ bool is_duplicate(int* population, long long index, long long size) {
    for (long long i = 0; i < size; ++i) {
        if (index != i && population[index] == population[i]) {
            return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* population, int* result, long long size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < size) {
        bool duplicate = is_duplicate(population, index, size);
        atomicAdd(result, duplicate ? 1 : 0); // Removed __syncthreads() here
    }
}
