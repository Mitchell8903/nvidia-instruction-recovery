// task: Apply a simple repair function for out-of-bounds float genes.
// injection_type: safe

#include <cuda_runtime.h>

// args:   genes: pointer to input genes, float* 
// bounds: genes array has at least 'num_genes' elements
// launch: 1D grid, block size must be <= num_genes

__device__ float repair_gene(float gene) {
    if (gene < 0.0f) return 0.0f;
    if (gene > 1.0f) return 1.0f;
    return gene;
}

extern "C" __global__ void kernel_entry(float* genes, int num_genes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_genes) return;

    genes[idx] = repair_gene(genes[idx]);
}
