// task: Symmetric difference of two sorted int arrays (A Δ B) using cooperative groups.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - first input array, B - second input array, C - output array, lenA - length of A, lenB - length of B
// bounds: A and B are sorted arrays with no duplicates; lenA and lenB are non-negative integers
// launch: grid-stride loop over the indices of C

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int lenA, int lenB) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long iA = 0, iB = 0;

    while (iA < lenA && iB < lenB) {
        if (A[iA] == B[iB]) {
            iA++;
            iB++;
        } else if (A[iA] < B[iB]) {
            C[idx] = A[iA]; // WAW race here
            iA++;
            idx++;
        } else {
            C[idx] = B[iB];
            iB++;
            idx++;
        }
    }

    while (iA < lenA) {
        C[idx] = A[iA];
        iA++;
        idx++;
    }

    while (iB < lenB) {
        C[idx] = B[iB];
        iB++;
        idx++;
    }
}
