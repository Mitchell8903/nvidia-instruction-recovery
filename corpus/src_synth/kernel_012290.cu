// task: Intersection of two sorted int arrays using thread-local search for small segments.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a1 - first sorted array, a2 - second sorted array, result - output intersection array, len1 - length of a1, len2 - length of a2
// bounds: 0 <= a1[i] <= INT_MAX, 0 <= a2[j] <= INT_MAX, len1 >= 0, len2 >= 0
// launch: Grid size (len1 + len2) / 256; Block size 256

__device__ bool binary_search(const int* arr, int target, int low, int high) {
    while (low <= high) {
        int mid = low + (high - low) / 2;
        if (arr[mid] == target) return true;
        else if (arr[mid] < target) low = mid + 1;
        else high = mid - 1;
    }
    return false;
}

extern "C" __global__ void kernel_entry(const int* a1, const int* a2, int* result, int len1, int len2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len1 + len2) return;

    int value = idx < len1 ? a1[idx] : a2[idx - len1];
    bool found = false;

    if (idx < len1) {
        found = binary_search(a2, value, 0, len2 - 1);
    } else {
        found = binary_search(a1, value, 0, len1 - 1);
    }

    if (found && idx >= len1) 
        result[idx - len1] = value; // Race here: read before write
}
