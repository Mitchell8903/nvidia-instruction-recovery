// task: Evaluate fitness of float chromosomes, one thread per gene, sum reduced per chromosome.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   chroms (input): input chromosomes as a 2D array
// bounds: chroms is at least (1, 1) and all elements are valid floats
// launch: gridDim.x * blockDim.x must be at least the number of genes in all chromosomes

__device__ float eval_chromosome(float* chrom) {
    int gene = blockIdx.x * blockDim.x + threadIdx.x;
    if (gene >= blockDim.x * gridDim.x) return 0.0f; // Bounds check
    return chrom[gene];
}

extern "C" __global__ void kernel_entry(float* d_chroms, float* d_results) {
    int gene = blockIdx.x * blockDim.x + threadIdx.x;
    if (gene >= blockDim.x * gridDim.x) return; // Bounds check

    int chrom_idx = gene / blockDim.x;
    int offset = gene % blockDim.x;

    __shared__ float s_chrom[256];
    s_chrom[offset] = eval_chromosome(d_chroms + chrom_idx * blockDim.x);
    
    if (offset < 128) { // Introduce barrier divergence
        __syncthreads();
    }

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (offset < stride && offset + stride < blockDim.x) {
            s_chrom[offset] += s_chrom[offset + stride];
        }
        __syncthreads();
    }

    if (offset == 0) {
        d_results[chrom_idx] = s_chrom[0];
    }
}
