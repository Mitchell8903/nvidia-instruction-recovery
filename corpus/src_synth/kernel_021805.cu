// task: Apply DE exponential crossover for double population, generating trial vector.
// injection_type: safe

// args:   parent1: Pointer to first parent vector in global memory
//         parent2: Pointer to second parent vector in global memory
//         trial: Pointer to trial vector output in global memory
//         popSize: Size of the population (number of vectors)
//         dim: Dimension of each vector
// bounds: 0 <= i < popSize for parent1 and parent2 indices
// launch: grid stride loop with popSize threads per block

#include <cuda_runtime.h>

__device__ double crossover(double a, double b) {
    return (a + b) / 2.0;
}

extern "C" __global__ void kernel_entry(const double* parent1, const double* parent2, double* trial, int popSize, int dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < popSize * dim) {
        int vecIdx = idx / dim;
        int elemIdx = idx % dim;

        if (vecIdx % 2 == 0) {
            trial[idx] = parent1[idx];
        } else {
            trial[idx] = crossover(parent1[idx], parent2[idx]);
        }
    }

    __syncthreads();
}
