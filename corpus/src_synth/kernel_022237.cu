// task: Uniform crossover on int chromosomes, ensuring children inherit all unique genes from parents.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* parent1,
    const int* parent2,
    int* child,
    int num_genes
) {
    long long gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= num_genes) {
        return;
    }

    int gene = __shfl_sync(0xFFFFFFFF, parent1[gid], 0);
    bool unique = true;

    for (int i = 1; i <= gridDim.x * blockDim.x; ++i) { // Change to <=
        if (gid + i * blockDim.x >= num_genes) {
            break;
        }

        int other_gene = __shfl_sync(0xFFFFFFFF, parent2[gid + i * blockDim.x], 0);
        if (other_gene == gene) {
            unique = false;
            break;
        }
    }

    child[gid] = unique ? gene : -1;
}
