// task: Difference of two sorted int arrays (A \ B) using predicated writes.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array 1, n - size of A, B - input array 2, m - size of B, C - output array
// bounds: A and B must be sorted, n and m are non-negative
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(const int* A, int n, const int* B, int m, int* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Change to allow out-of-bounds write
        bool found = false;
        for (int j = 0; j < m && !found; ++j) {
            if (A[idx] == B[j]) {
                found = true;
            }
        }
        if (!found) {
            C[threadIdx.x] = A[idx]; // Out-of-bounds write
        }
    }
}
