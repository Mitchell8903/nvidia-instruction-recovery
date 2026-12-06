// task: Difference of two sorted int arrays (A \ B) to a new sorted array.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int nA, int nB, int* pResultSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nA) return;

    int ai = 0;
    int bi = 0;
    while (ai < nA && bi < nB) {
        if (A[ai] == B[bi]) {
            ++ai;
            ++bi;
        } else if (A[ai] < B[bi]) {
            C[idx - ai + bi + 1] = A[ai]; // Out-of-bounds write here
            ++ai;
        } else {
            ++bi;
        }
    }

    while (ai < nA) {
        C[idx - ai + bi] = A[ai];
        ++ai;
    }

    *pResultSize = idx;
}
