// task: Evaluate float fitness in-place for a population segment.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pop - input population of floats; fit - output fitness array; N - number of individuals
// bounds: 0 <= i < N, pop and fit are allocated with at least N elements
// launch: grid-stride loop over population

__device__ float calculateFitness(float x) {
    return x * x + 2.0f * x + 1.0f; // Example fitness function
}

extern "C" __global__ void kernel_entry(float* pop, float* fit, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float value = pop[idx];
    fit[idx] = calculateFitness(value); // Removed __syncthreads() here
}
