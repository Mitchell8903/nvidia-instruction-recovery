// task: Perform swap mutation for int permutation population.
// injection_type: safe

#include <cuda_runtime.h>

// args:   popSize: population size, idx1: index of first element to swap, idx2: index of second element to swap
// bounds: 0 <= idx1, idx2 < popSize
// launch: grid-stride loop; block size must be at least 2

extern "C" __global__ void kernel_entry(int* population, int popSize, int idx1, int idx2) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= popSize || idx1 == idx2) return;

    if (idx1 < tid && tid < idx2) {
        int temp = population[tid];
        population[tid] = population[tid + 1];
        population[tid + 1] = temp;
    }
}
