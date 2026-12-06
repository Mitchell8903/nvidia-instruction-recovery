// task: Initialize double population with values from a cached random stream using L2 hints.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   double* pop - Population to initialize, char* seed - Random stream seed, int size - Size of the population
// bounds: size > 0, seed points to a valid random stream with enough data for size elements
// launch: grid-stride loop over population

__device__ void load_random_value(char* seed, int index, double* value) {
    // Simplified example assuming seed is a linear array of integers
    *value = (double)((unsigned int)*seed + index * 131) / 4294967295.0;
}

extern "C" __global__ void kernel_entry(double* pop, char* seed, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        double value;
        load_random_value(seed + idx * sizeof(char), idx, &value);
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Barrier divergence
        pop[idx] = value;
    }
}
