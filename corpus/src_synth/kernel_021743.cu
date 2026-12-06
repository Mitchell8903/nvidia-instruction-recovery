// task: Apply age-based replacement strategy for float population.
// injection_type: safe

#include <cuda_runtime.h>

// args:   population: float array of ages to be processed
// bounds: population is a valid pointer, grid and block sizes are positive
// launch: one thread per age in the population

extern "C" __global__ void kernel_entry(float* population) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float age = population[idx];
    // Apply age-based replacement strategy
    if (age > 65.0f) {
        population[idx] = -1.0f; // Example: replace ages over 65 with -1
    }

    __syncthreads();
}
