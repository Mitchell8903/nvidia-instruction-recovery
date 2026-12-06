// task: Difference of two sorted int arrays (A \ B), where B contains sentinels.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array A, nA - number of elements in A
// bounds: A is sorted and contains no sentinels; nA > 0
// launch: 1D block with at least nA threads

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* C, int nA) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nA) return;

    int a = A[idx];
    while (B[0] < a && B[1] != -1) {
        B++;
    }
    C[idx + 1] = B[0] == a ? 0 : a; // Out-of-bounds write
}
