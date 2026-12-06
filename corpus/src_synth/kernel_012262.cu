// task: Intersection of two sorted int arrays, outputting indices of common elements from A.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - pointer to first sorted array, B - pointer to second sorted array, nA - length of A, nB - length of B, result - output buffer for indices of common elements in A
// bounds: A and B are sorted arrays, 0 <= nA, nB < INT_MAX
// launch: at least one block with enough threads to cover all elements in A and B

__device__ void binarySearch(const int* arr, int target, int start, int end, int& index) {
    while (start <= end) {
        int mid = start + (end - start) / 2;
        if (arr[mid] == target) {
            index = mid;
            return;
        } else if (arr[mid] < target) {
            start = mid + 1;
        } else {
            end = mid - 1;
        }
    }
    index = -1;
}

extern "C" __global__ void kernel_entry(const int* A, const int* B, int nA, int nB, int* result) {
    int aIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (aIdx >= nA) return;

    int bIdx = 0;
    binarySearch(B, A[aIdx], 0, nB - 1, bIdx);
    if (bIdx != -1) result[blockIdx.x * blockDim.x / 2 + threadIdx.x] = aIdx; // Removed __syncthreads()
}
