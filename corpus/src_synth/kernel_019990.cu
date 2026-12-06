// task: Reorder atom IDs for optimized memory access (int, permutation array generation).
// injection_type: safe

#include <cuda_runtime.h>

// args:   ids - input array of atom IDs, perm - permutation array, n - number of atoms
// bounds: 0 <= ids[i] < n for all i; 0 <= perm[i] < n for all i; 0 <= i < n
// launch: gridDim.x * blockDim.x >= n

__device__ void reorder(int* __restrict__ ids, int* __restrict__ perm, int* __restrict__ reordered_ids, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        reordered_ids[idx] = ids[perm[idx]];
    }
}

extern "C" __global__ void kernel_entry(int* ids, int* perm, int* reordered_ids, int n) {
    reorder(ids, perm, reordered_ids, n);
}
