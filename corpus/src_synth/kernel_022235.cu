// task: Single point crossover on double chromosomes, generating two children simultaneously.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   parent1 - Pointer to the first parent chromosome (double)
//         parent2 - Pointer to the second parent chromosome (double)
//         child1  - Pointer to the first child chromosome (double)
//         child2  - Pointer to the second child chromosome (double)
//         crossover_point - The point at which crossover occurs (int)
// bounds: parent1, parent2, child1, child2 must be valid pointers
// launch: grid stride loop with bounds check

extern "C" __global__ void kernel_entry(double* parent1, double* parent2, double* child1, double* child2, int crossover_point) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < crossover_point) {
        child1[idx] = parent1[idx];
        // Removed __syncthreads() here
        child2[idx] = parent2[idx];
    } else {
        child1[idx] = parent2[idx - crossover_point];
        // Removed __syncthreads() here
        child2[idx] = parent1[idx - crossover_point];
    }
}
