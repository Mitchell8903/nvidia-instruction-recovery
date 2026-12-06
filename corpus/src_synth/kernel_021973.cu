// task: Evaluate fitness for float individuals with variable-length genomes.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* fitness_scores, const float* genome_data, int individual_count, int max_genome_length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= individual_count) return;

    float fitness = 0.0f;
    for (int i = 0; i < max_genome_length; ++i) {
        // Example fitness function: sum of genome values
        fitness += genome_data[idx * max_genome_length + i];
    }

    atomicAdd(&fitness_scores[idx], fitness); // Missing __syncthreads() here
}
