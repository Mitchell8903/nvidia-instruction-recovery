// task: Compute INTERSECT of two unsorted float arrays using a hash set.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A (float array 1), B (float array 2), C (output intersect array)
// bounds: None, assume A and B have n elements each, C can hold at most n elements
// launch: One block with one thread per element in A

__device__ bool hash_set_contains(float* set, int size, float value) {
    for (int i = 0; i < size; ++i) {
        if (set[i] == value) return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int n) {
    int idx = threadIdx.x;
    if (idx >= n) return;

    if (hash_set_contains(B, n, A[idx]) && !hash_set_contains(C, idx, A[idx])) {
        C[idx + 1] = A[idx]; // Out-of-bounds write
    }
}
