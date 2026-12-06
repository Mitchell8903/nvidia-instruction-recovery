// task: Replacement strategy: Replace worst P% of population with best P% of offspring.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* population, char* offspring, int populationSize, float P) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= populationSize) return;

    int replaceIdx = (int)(populationSize * (1.0 - P));
    // Removed __syncthreads()
    if (idx < replaceIdx) {
        population[idx] = offspring[idx];
    }
}
