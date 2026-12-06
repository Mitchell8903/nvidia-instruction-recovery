// task: Find `int` intersection of two sorted arrays `A` and `B` (merge-like search)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - pointer to first array, B - pointer to second array, sizeA - length of A, sizeB - length of B
// bounds: A and B are sorted in ascending order
// launch: grid-stride loop, no dependencies on thread index

__device__ int binarySearch(int* arr, int size, int target) {
    int low = 0;
    int high = size - 1;
    while (low <= high) {
        int mid = low + (high - low) / 2;
        if (arr[mid] == target) return mid;
        else if (arr[mid] < target) low = mid + 1;
        else high = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* A, int* B, int sizeA, int sizeB, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sizeA) return;

    int target = A[idx];
    int pos = binarySearch(B, sizeB, target);
    if (pos != -1) {
        *result = 1; // Removed atomicAdd to introduce WAW race
    }
}
