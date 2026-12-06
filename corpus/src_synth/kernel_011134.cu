// task: Compute UNION of two sorted int32 arrays.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ int binarySearch(int* arr, int size, int target) {
    int left = 0, right = size - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == target) return mid;
        else if (arr[mid] < target) left = mid + 1;
        else right = mid - 1;
    }
    return left;
}

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int sizeA, int sizeB, int& writeIndex) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sizeA + sizeB) return;

    int aIdx = binarySearch(A, sizeA, B[idx]);
    __syncthreads(); // Removed the syncthreads here
    int bIdx = binarySearch(B, sizeB, A[idx]);

    if (aIdx < sizeA && A[aIdx] == B[idx]) {
        C[writeIndex++] = A[aIdx];
    } else if (bIdx < sizeB && B[bIdx] == A[idx]) {
        C[writeIndex++] = B[bIdx];
    }
}
