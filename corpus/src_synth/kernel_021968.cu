// task: Perform a fused mutation and constraint satisfaction for float individuals.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_individuals - input/output array of individuals
//         d_constraints - array of constraints
// bounds: d_individuals has size N, d_constraints has size M, where N and M are positive integers
// launch: grid-stride loop over each individual with block size Bx = sqrt(N), By = 1, Bz = 1

__device__ float mutate(float individual) {
    // Implement mutation logic here
    return individual + __sinf(individual); // Example mutation: add sine of the individual
}

__device__ bool satisfiesConstraints(float individual, const float* constraints, int M) {
    for (int j = 0; j < M; ++j) {
        if (individual < constraints[j]) {
            return false;
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(float* d_individuals, const float* d_constraints, int N, int M) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) {
        return; // Bounds check
    }

    float individual = d_individuals[idx];
    individual = mutate(individual);

    if (!satisfiesConstraints(individual, d_constraints, M)) {
        individual = 0.0f; // Constraint violation handling
    }

    // Remove the syncthreads to introduce WAR data race
    // __syncthreads(); 

    d_individuals[idx] = individual;
}
