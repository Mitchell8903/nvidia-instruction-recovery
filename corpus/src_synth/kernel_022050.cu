// task: Initialize float population with random values for each gene, using a different seed per chromosome.
// injection_type: oob_read

#include <cuda_runtime.h>
#include <curand_kernel.h>

extern "C" __global__ void kernel_entry(
    float* population,
    unsigned int num_chromosomes,
    unsigned int num_genes_per_chromosome,
    curandState* states) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(num_chromosomes * num_genes_per_chromosome)) { // Modified line
        unsigned int chromosome = idx / num_genes_per_chromosome;
        unsigned int gene = idx % num_genes_per_chromosome;
        curand_init(chromosome, gene, 0, &states[idx]);
        population[idx] = curand_uniform(&states[idx]);
    }
}
