// task: Difference of two sorted long arrays (int64_t) (A \ B).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array, lenA - length of A, lenB - length of B
// bounds: Both arrays are sorted in ascending order. lenA and lenB are positive.
// launch: Grid-stride loop over the longer array.

extern "C" __global__ void kernel_entry(const int64_t* A, const int64_t* B, int64_t* C, size_t lenA, size_t lenB) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lenA) return;

    while (idx < lenA && idx > 0) { // Injected change: shift index by -1
        bool found = false;
        for (long long j = 0; j < lenB; ++j) {
            if (A[idx] == B[j]) {
                found = true;
                break;
            }
        }
        if (!found) {
            C[idx] = A[idx];
            __syncthreads();
            return;
        }
        idx += blockDim.x * gridDim.x;
    }
}
