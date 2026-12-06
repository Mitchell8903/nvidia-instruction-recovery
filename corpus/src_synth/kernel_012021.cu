// task: Difference of two sorted int arrays (A \ B), processing disjoint segments concurrently.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input array A (sorted)
//         B - input array B (sorted)
//         C - output array to store elements in A but not in B
//         lenA - length of array A
//         lenB - length of array B
// bounds: 0 <= i < lenA, 0 <= j < lenB
// launch: grid-stride loop over A and B segments concurrently

__device__ bool binarySearch(int* arr, int target, int left, int right) {
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == target) return true;
        if (arr[mid] < target) left = mid + 1;
        else right = mid - 1;
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int lenA, int lenB) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < lenA) {
        bool found = binarySearch(B, A[idx], 0, lenB - 1); // Missing __syncthreads()
        if (!found) C[idx] = A[idx];
    }
}
