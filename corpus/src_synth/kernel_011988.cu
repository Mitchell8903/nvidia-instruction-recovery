// task: Intersection of two sorted int arrays, storing only common elements.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr1 - first sorted array
//        arr2 - second sorted array
//        out  - output buffer for intersection
// bounds: arr1 and arr2 must be sorted, no size restrictions
// launch: grid-stride loop with block size of at least 1

__device__ bool inBounds(int* arr, int idx, int size) {
    return idx >= 0 && idx < size;
}

extern "C" __global__ void kernel_entry(int* arr1, int* arr2, int* out, int size1, int size2) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= size1) return;

    int val = arr1[globalIdx];
    int left = 0;
    int right = size2 - 1;
    bool found = false;

    while (left <= right) {
        long long mid = left + (right - left) / 2;
        if (arr2[mid] == val) {
            out[globalIdx] = val; // Remove __syncthreads() here
            found = true;
            break;
        } else if (arr2[mid] < val) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    if (!found) out[globalIdx] = -1; // Not in arr2
}
