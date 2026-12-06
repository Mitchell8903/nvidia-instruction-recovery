// task: Calculate fitness for bitstring chromosomes, summing up contributions from specific gene pairs.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   chrom (input, char*, chromosomes), fitness (output, float*, total fitness per chromosome)
// bounds: chrom length is a multiple of 16, numChroms > 0
// launch: grid stride loop over chroms, block size should be at least 16

extern "C" __global__ void kernel_entry(char* chrom, float* fitness, int numChroms) {
    const int chromIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (chromIndex >= numChroms) return;

    char* chromosome = chrom + chromIndex * 16; // Each chromosome has 16 genes
    float localFitness = 0.0f;

    for (int i = 0; i < 15; ++i) {
        for (int j = i + 1; j < 16; ++j) {
            int genePairIndex = i * 16 + j;
            if (genePairIndex >= 240) break; // Bounds check to avoid out-of-bounds access

            char gene1 = chromosome[i]; // Read before write
            char gene2 = chromosome[j];

            // Hypothetical fitness contribution calculation
            float contribution = abs(gene1 - gene2);
            localFitness += contribution;
        }
    }

    __syncthreads(); // Add missing barrier here to fix the race

    fitness[chromIndex] = localFitness;
}
