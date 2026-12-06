// task: Intersection of two sorted int arrays, handling negative numbers.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr1 - pointer to the first sorted array
//        arr2 - pointer to the second sorted array
//        len1 - length of the first array
//        len2 - length of the second array
//        result - pointer to store the intersection result
// bounds: arr1 and arr2 are sorted, len1 and len2 are non-negative
// launch: grid stride loop with 2D blocks

__device__ int binarySearch(int* arr, int target, int start, int end) {
    while (start <= end) {
        int mid = start + (end - start) / 2;
        if (arr[mid] == target) {
            return mid;
        } else if (arr[mid] < target) {
            start = mid + 1;
        } else {
            end = mid - 1;
        }
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* arr1, int* arr2, int len1, int len2, int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len2) return;

    int target = arr2[idx];
    long long globalIdx = (long long)blockIdx.y * gridDim.y * blockDim.x * blockDim.y +
                          blockIdx.x * blockDim.x + threadIdx.x;

    if (binarySearch(arr1, target, 0, len1 - 1) != -1) {
        result[globalIdx] = target; // Removed __syncthreads() here
    }
}
