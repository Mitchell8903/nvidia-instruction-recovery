// task: Perform a fused fitness evaluation and non-dominated sorting for float.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   population[0]: fitness values (float), population[1]: other data (char)
// bounds: population size is at least 2, block size is a power of 2
// launch: dynamic grid and block sizes, varying population size

__device__ float fmaxf(float a, float b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(float* population, char* other_data, int population_size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= population_size / 2) return;

    float fitness_i = population[tid * 2];
    float fitness_j = population[tid * 2 + 1];

    bool dominates_i = true, dominates_j = true;

    for (int k = tid + 1; k < population_size / 2; ++k) {
        float other_i = population[k * 2];
        float other_j = population[k * 2 + 1];

        if ((fitness_i > other_i && fitness_j >= other_j) ||
            (fitness_i >= other_i && fitness_j > other_j)) {
            dominates_i = false;
        }

        if ((fitness_j > other_j && fitness_i >= other_i) ||
            (fitness_j >= other_j && fitness_i > other_i)) {
            dominates_j = false;
        }
    }

    if (dominates_i) {
        __syncthreads(); // Remove this barrier
        population[tid * 2] = fmaxf(population[tid * 2], population[(tid + 1) * 2]);
        population[tid * 2 + 1] = fmaxf(population[tid * 2 + 1], population[(tid + 1) * 2 + 1]);
    }

    if (dominates_j) {
        __syncthreads(); // Remove this barrier
        population[tid * 2 + 1] = fmaxf(population[tid * 2 + 1], population[(tid - 1) * 2 + 1]);
        population[tid * 2] = fmaxf(population[tid * 2], population[(tid - 1) * 2]);
    }
}
