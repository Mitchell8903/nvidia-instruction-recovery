// task: Arithmetic crossover on double chromosomes, where alpha is randomly chosen per gene.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* parent1, double* parent2, double* child, const int num_genes) {
    const int gene_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (gene_idx >= num_genes) return;

    double alpha = __sinf(gene_idx); // Randomly chosen per gene
    child[gene_idx] = parent1[gene_idx] * alpha + parent2[gene_idx] * (1.0 - alpha);
}
