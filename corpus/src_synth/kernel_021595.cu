// task: Initialize int permutation population for TSP problem.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void initializePermutation(int* perm, int n) {
    for (int i = 0; i <= n; ++i) { // Out-of-bounds write here
        perm[i] = i;
    }
}

extern "C" __global__ void kernel_entry(int* population, int pop_size, int perm_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pop_size) return;

    initializePermutation(population + idx * perm_size, perm_size);
}
