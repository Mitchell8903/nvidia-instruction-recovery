// task: Apply a complex repair mechanism to double precision individuals.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double apply_complex_repair(double individual) {
    // Simulate a complex repair mechanism
    return individual * 0.5 + 1.0;
}

extern "C" __global__ void kernel_entry(double* individuals, long long num_individuals) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_individuals) {
        return;
    }

    // Remove the syncthreads to introduce a race
    individuals[idx] = apply_complex_repair(individuals[idx]);
}
