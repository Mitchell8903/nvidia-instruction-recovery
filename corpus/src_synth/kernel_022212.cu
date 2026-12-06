// task: Whole arithmetic recombination on float chromosomes, creating children as weighted average.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pChromosA    - Pointer to parent chromosome A data
//         pChromosB    - Pointer to parent chromosome B data
//         pChildren    - Pointer to children data to be filled
//         weights      - Weights for the weighted average
//         numGenes     - Number of genes in each chromosome
// bounds: All pointers are valid and accessible. numGenes > 0.
// launch: Grid stride loop over genes, block size must be <= numGenes

extern "C" __global__ void kernel_entry(float* pChromosA, float* pChromosB, float* pChildren, const float* weights, int numGenes) {
    int gene = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (gene < numGenes && threadIdx.x % 2 == 0) { // Divergent barrier
        __syncthreads();
    }
    
    if (gene < numGenes) {
        float childValue = (pChromosA[gene] * weights[0]) + (pChromosB[gene] * weights[1]);
        pChildren[gene] = childValue;
    }
}
