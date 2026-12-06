// task: Apply a scaling function to the fitness values of a float population.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   fitnesses: input array of fitness values; scale_factor: scaling factor; output: output array of scaled fitness values
// bounds: 0 <= i < pop_size, where pop_size is the size of the population
// launch: grid-stride loop over i

__device__ float apply_scale(float fitness, float scale_factor) {
    return fitness * scale_factor;
}

extern "C" __global__ void kernel_entry(float* fitnesses, float scale_factor, float* output, int pop_size) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= pop_size) {  // Injection: change '<' to '<='
        float scaled_fitness = apply_scale(fitnesses[i], scale_factor);
        output[i] = scaled_fitness;
    }
}
