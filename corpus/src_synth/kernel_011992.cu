// task: Intersection of two sorted int arrays, where A is much smaller than B.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int binarySearch(const int* array, int size, int target) {
    int left = 0;
    int right = size - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (array[mid] == target)
            return mid;
        else if (array[mid] < target)
            left = mid + 1;
        else
            right = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(const int* A, int sizeA, const int* B, int sizeB, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < sizeA) {
        int value = A[idx];
        if (binarySearch(B, sizeB, value) != -1) {
            output[idx + 1] = value; // OOB write
        }
    }
}
