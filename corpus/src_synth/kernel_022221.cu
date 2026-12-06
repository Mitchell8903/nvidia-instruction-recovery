// task: Two point crossover on int chromosomes, writing offspring to global memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   parent1 - pointer to first parent chromosome (int)
//         parent2 - pointer to second parent chromosome (int)
//         offspring - pointer to where offspring will be written (int)
//         length  - number of genes in each chromosome (int)
// bounds: 0 <= *parent1, *parent2 < INT_MAX
// launch: grid-stride loop with length/32 blocks and 32 threads per block

__device__ void swap(int* a, int* b) {
    int temp = *a;
    *a = *b;
    *b = temp;
}

extern "C" __global__ void kernel_entry(const int* parent1, const int* parent2, int* offspring, int length) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < length) {
        if (tid % 3 == 0) {
            swap(&offspring[tid], &offspring[tid + length / 3]); // OOB write here
        } else if (tid % 3 == 1) {
            swap(&offspring[tid], &offspring[tid + 2 * length / 3]);
        }
    }
}
