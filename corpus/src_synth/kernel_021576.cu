// task: Evaluate multi-objective float fitness functions for a population
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* population, float* fitness1, float* fitness2, int pop_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= pop_size) {
        return;
    }
    
    // Evaluate first objective function
    float f1 = population[idx] * 2.0f; // Example operation
    
    // Evaluate second objective function
    float f2 = population[idx] * 3.0f + 1.0f; // Example operation
    
    // Store fitness values in output arrays without synchronization
    fitness1[idx] = f1;
    fitness2[idx] = f2;
}
