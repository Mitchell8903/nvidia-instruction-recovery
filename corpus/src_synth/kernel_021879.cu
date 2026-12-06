// task: Apply fused crossover and mutation to a float individual.
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define INDIVIDUAL_SIZE 1024

extern "C" __global__ void kernel_entry(float *individual, const float *parent1, const float *parent2, float mutation_rate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < INDIVIDUAL_SIZE) {
        float parent1_val = parent1[idx];
        float parent2_val = parent2[idx];
        
        // Fused crossover and mutation
        float child_val = ((parent1_val + parent2_val) / 2.0f);
        child_val += __sinf(child_val * mutation_rate); // Simple mutation using sine
        
        individual[idx] = child_val;
    }
}
