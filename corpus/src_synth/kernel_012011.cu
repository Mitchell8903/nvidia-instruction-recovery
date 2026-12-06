// task: Difference of two sorted char (int8) arrays (A \ B), producing a sorted int8 array.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - sorted input array 1, lenA - length of A,
//         B - sorted input array 2, lenB - length of B,
//         C - output difference array
// bounds: A and B are sorted; no duplicates within each array;
// launch: at least max(lenA, lenB) threads
extern "C" __global__ void kernel_entry(const char* A, int lenA, const char* B, int lenB, char* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lenA + lenB) return;

    if (idx < lenA) {
        C[idx] = A[idx];
    } else {
        C[idx] = B[idx - lenA]; // OOB WRITE: should be C[idx - 1]
    }
}
