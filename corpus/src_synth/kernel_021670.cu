// task: Apply subtree crossover for two GP individuals, producing two offspring.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* parent1,   // GP individual 1 as a sequence of chars
    char* parent2,   // GP individual 2 as a sequence of chars
    char* offspring1, // Offspring 1 as a sequence of chars
    char* offspring2, // Offspring 2 as a sequence of chars
    int parentLen,    // Length of both parents (assumed equal)
    int subtreeSize   // Size of the subtree to crossover
) {
    __shared__ char sharedParent1[1024];
    __shared__ char sharedParent2[1024];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < parentLen) {
        sharedParent1[threadIdx.x] = parent1[idx];
        sharedParent2[threadIdx.x] = parent2[idx];
    }
    __syncthreads();

    int crossoverPoint = idx + subtreeSize;
    if (crossoverPoint >= parentLen) return;

    char temp = sharedParent1[crossoverPoint];
    sharedParent1[crossoverPoint] = sharedParent2[crossoverPoint];
    sharedParent2[crossoverPoint] = temp;

    __syncthreads();

    if (idx < parentLen) {
        offspring1[idx] = sharedParent1[idx];
        offspring2[idx] = sharedParent2[idx];
    }
}
