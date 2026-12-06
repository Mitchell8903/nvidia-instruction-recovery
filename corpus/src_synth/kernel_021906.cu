// task: Validate int permutation individuals for uniqueness of elements.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ bool is_unique(int* perm, int size) {
    if (size == 0) return true;

    for (int i = 0; i < size - 1; ++i) {
        for (int j = i + 1; j <= size; ++j) { // oob_write: change '<' to '<='
            if (perm[i] == perm[j]) return false;
        }
    }

    return true;
}

extern "C" __global__ void kernel_entry(int* perms, bool* results, int num_perms, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_perms) return;

    results[idx] = is_unique(perms + idx * size, size);
}
