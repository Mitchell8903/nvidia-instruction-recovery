// task: Perform ordered crossover (OX1) for permutation-based int chromosomes.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   parent1, parent2, child1, child2, chrom_length - input/output parameters for chromosome permutations
// bounds: 0 <= parent1[i], parent2[i] < chrom_length for all i; child1 and child2 have the same length as parent1 and parent2
// launch: grid-stride loop; each block processes one pair of children

extern "C" __global__ void kernel_entry(int* parent1, int* parent2, int* child1, int* child2, int chrom_length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= chrom_length) return;

    int i = 0;
    while (parent1[idx] == parent2[i]) ++i; // Move the barrier here
    __syncthreads(); // Add a barrier here
    int j = i;

    for (; i < chrom_length; ++i) {
        child1[idx] = parent1[i];
        child2[idx] = parent2[i];

        if (parent2[j] != parent1[idx]) ++j;
    }
}
