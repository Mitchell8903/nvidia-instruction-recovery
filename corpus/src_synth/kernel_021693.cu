// task: Apply cut-and-splice crossover for variable-length int chromosomes.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   parent1: Pointer to the first parent chromosome
//         parent2: Pointer to the second parent chromosome
//         offspring: Pointer to the offspring chromosome
//         length: Length of the chromosomes (inclusive)
// bounds: length > 0, parent1 and parent2 must be at least 'length' elements long
// launch: gridDim.x * blockDim.x >= length

extern "C" __global__ void kernel_entry(int* parent1, int* parent2, int* offspring, int length) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        offspring[idx] = parent1[idx];
        offspring[idx] += parent2[idx];  // Removed __syncthreads()
        __syncthreads();
        offspring[idx] -= parent1[idx];
    }
}
