// task: Difference of two sorted int arrays (A \ B), producing a count of elements unique to A.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - device pointer to first sorted array, n - number of elements in A, B - device pointer to second sorted array, m - number of elements in B
// bounds: A and B are sorted arrays with no duplicates within each
// launch: 1D grid-stride loop, block size can be varied

extern "C" __global__ void kernel_entry(int* A, int n, int* B, int m, int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int i = 0, j = 0;
    while (i < n && j < m) {
        if (A[idx] == B[j]) {
            ++j;
            break;
        } else if (A[idx] < B[j]) {
            atomicAdd(result, 1);
            // Remove the synchronization barrier
            break;
        }
        ++j;
    }

    // If A[idx] is not found in B
    if (i < n && j == m) {
        atomicAdd(result, 1);
    }
}
