// task: Generate random unsigned short integers for gene values.
// injection_type: safe

#include <cuda_runtime.h>

__device__ unsigned short generate_random(unsigned int seed) {
    // LCG parameters
    const unsigned int a = 1664525;
    const unsigned int c = 1013904223;
    return (a * seed + c) & 0xFFFF; // Mask to get 16 bits
}

extern "C" __global__ void kernel_entry(unsigned short* genes, unsigned int* seeds, int num_genes) {
    const int gene_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (gene_index < num_genes) {
        genes[gene_index] = generate_random(seeds[gene_index]);
    }
}
