// task: Intersection of two sorted int arrays using a hash-join style algorithm.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A (sorted array of integers), B (sorted array of integers), C (output array to store intersection)
// bounds: Both A and B are sorted in ascending order, both have at least one element.
// launch: Each thread will handle a pair of elements from A and B.

__device__ int binarySearch(int* arr, int size, int target) {
    int left = 0, right = size - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == target)
            return mid;
        else if (arr[mid] < target)
            left = mid + 1;
        else
            right = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* A, int* B, int* C) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= sizeof(A) / sizeof(A[0])) return;

    int a = A[globalIdx];
    int b = binarySearch(B, sizeof(B) / sizeof(B[0]), a);
    if (b != -1)
        C[globalIdx] = a;  // Injected WAW data race here
}
