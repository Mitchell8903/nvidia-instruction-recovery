// task: Evaluate fitness of double chromosomes, with a bonus for diversity among neighboring genes.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   chroms: pointer to input chromosome data (char*), pop_size: population size (int), 
//         num_genes: number of genes per chromosome (int), fitnesses: pointer to output fitness data (float*)
// bounds: pop_size > 0, num_genes > 0
// launch: grid stride loop over chromosomes, each thread processes one

__device__ float diversity_bonus(int gene1, int gene2) {
    if (abs(gene1 - gene2) == 1) return 0.5f;
    return 0.0f;
}

extern "C" __global__ void kernel_entry(char* chroms, int pop_size, int num_genes, float* fitnesses) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pop_size) return;

    int total_fitness = 0;
    for (int i = 0; i <= num_genes; ++i) { // Change here: shift write index by +1
        int gene_value = static_cast<int>(chroms[idx * num_genes + i]);
        total_fitness += abs(gene_value);
        if (i > 0) {
            total_fitness += diversity_bonus(static_cast<int>(chroms[idx * num_genes + i - 1]), gene_value);
        }
    }

    fitnesses[idx] = static_cast<float>(total_fitness);
}
