// task: Difference of two sorted int arrays (A \ B) where B is in constant memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - pointer to the first array, n - size of the first array, B - pointer to the second array, m - size of the second array, result - pointer to the output array
// bounds: A and B are sorted arrays, 0 <= n, m < INT_MAX
// launch: grid-stride loop, block size should be at least 1

extern "C" __global__ void kernel_entry(int* A, int n, const int* B, int m, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int i = 0, j = 0;
    while (i < n && j < m) {
        if (A[idx] == B[j]) {
            i++;
            j++;
        } else if (A[idx] < B[j]) {
            result[i + j - (idx >= j)] = A[idx]; // OOB WRITE HERE
            i++;
        } else {
            j++;
        }
    }

    while (i < n) {
        result[i + j - idx] = A[idx];
        i++;
    }
}
