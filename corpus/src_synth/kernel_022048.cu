// task: Initialize int population with gene values chosen from a small fixed set.
// injection_type: safe

#include <cuda_runtime.h>

// args:   population: Output array to store the initialized genes, size_t N: Number of elements in the population, int* geneSet: Array containing the possible gene values, size_t geneSetSize: Size of the gene set
// bounds: 0 <= i < N, 0 <= geneSet[j] < INT_MAX for all valid indices
// launch: 1 block, N threads

__device__ __forceinline__ int getRandomGene(int* geneSet, size_t geneSetSize) {
    return geneSet[threadIdx.x % geneSetSize];
}

extern "C" __global__ void kernel_entry(int* population, size_t N, int* geneSet, size_t geneSetSize) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        population[idx] = getRandomGene(geneSet, geneSetSize);
    }
}
