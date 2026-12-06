// task: Apply inversion mutation for int permutation population.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pop - input permutation population [int*], size - number of permutations [int], perm_size - size of each permutation [int]
// bounds: pop is a valid pointer to an array of int arrays, size > 0, perm_size > 0
// launch: grid-stride loop with (size * perm_size) threads

__device__ void invert(int* perm, int perm_size) {
    for (int i = 0; i < perm_size / 2; ++i) {
        int j = perm_size - i - 1;
        if (i != j) {
            int temp = perm[i];
            perm[i] = perm[j];
            perm[j] = temp;
        }
    }
}

extern "C" __global__ void kernel_entry(int* pop, int size, int perm_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(size * perm_size)) {
        int perm_idx = idx / perm_size;
        invert(&pop[perm_idx * perm_size], perm_size);  // Removed __syncthreads()
    }
}
