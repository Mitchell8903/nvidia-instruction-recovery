// task: Perform cycle crossover (CX) for permutation-based int chromosomes.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   perm1 - first parent permutation
//         perm2 - second parent permutation
//         child - resulting child permutation
// bounds: 0 <= i < size of permutations
// launch: grid-stride loop, each thread handles a single element
extern "C" __global__ void kernel_entry(int* perm1, int* perm2, int* child) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = 3; // Example size of permutation, adjust as needed

    if (idx <= n) { // Out-of-bounds read introduced here
        int val = perm1[idx];
        int pos = 0;

        while (pos < n && perm2[pos] != val) {
            ++pos;
        }

        if (pos == n) {
            child[idx] = perm2[idx];
        } else {
            child[idx] = perm2[(pos + idx + 1) % n];
        }
    }
}
