// task: Apply gene-wise Gaussian mutation to double precision individuals.
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define MAX_GENE_SIZE 1024

// args:   double *individuals - Pointer to the array of individuals (each individual is a sequence of genes)
//        double *mutations   - Pointer to the array of mutation values
//        int    num_individuals - Number of individuals
//        int    gene_size       - Size of each individual's gene sequence
// bounds: gene_size <= MAX_GENE_SIZE
// launch: 1 block per individual, with thread count equal to gene size
extern "C" __global__ void kernel_entry(double *individuals, double *mutations, int num_individuals, int gene_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_individuals * gene_size) return;

    int individual_idx = idx / gene_size;
    int gene_idx = idx % gene_size;

    __shared__ double mutation_cache[MAX_GENE_SIZE];
    if (gene_idx < gene_size) {
        mutation_cache[gene_idx] = mutations[individual_idx * gene_size + gene_idx];
    }
    // Introduce barrier divergence by moving the syncthreads inside an if branch
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    individuals[idx] += mutation_cache[gene_idx];
}
