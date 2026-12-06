// task: Union of two sorted int arrays, storing only values from A that are not in B.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - sorted input array A, B - sorted input array B, C - output array
// bounds: lenA >= 0, lenB >= 0, lenC >= max(lenA, lenB)
// launch: grid-stride loop with at least one block per element in A

__device__ int binary_search(int* arr, int size, int target) {
    int left = 0;
    int right = size - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == target) return mid;
        else if (arr[mid] < target) left = mid + 1;
        else right = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int lenA, int lenB, int lenC) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lenA) return;

    int value = A[idx];
    if (binary_search(B, lenB, value) == -1) {
        C[idx] = value;
    }
}
