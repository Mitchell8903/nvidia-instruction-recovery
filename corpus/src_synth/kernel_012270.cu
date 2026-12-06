// task: Difference of two sorted int arrays (A \ B) using a hash-probe approach for B.
// injection_type: oob_read

// args:   A (input array), B (input array), C (output array), nA (number of elements in A), nB (number of elements in B)
// bounds: nA >= 0, nB >= 0
// launch: grid-stride loop, each thread processes one element from A

#include <cuda_runtime.h>

__device__ bool binarySearch(int* array, int size, int value) {
    int left = 0, right = size - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (array[mid] == value)
            return true;
        else if (array[mid] < value)
            left = mid + 1;
        else
            right = mid - 1;
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int nA, int nB) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nA)
        return;

    if (!binarySearch(B, nB, A[idx])) {
        C[idx] = A[idx];
    } else {
        C[idx] = -1; // Indicates B contains the element
    }
}
