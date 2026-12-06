// task: Batched binary search `float` array for multiple keys
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* values - input array to be searched
//         float* keys   - keys to search for in the input array
//         int* results  - output array where results will be stored
// bounds: values and keys arrays are of the same length, n > 0
// launch: n must be a multiple of blockDim.x

__device__ __forceinline__ int binarySearch(float value, float* arr, int left, int right) {
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == value) return mid;
        else if (arr[mid] < value) left = mid + 1;
        else right = mid - 1;
    }
    return -1; // Key not found
}

extern "C" __global__ void kernel_entry(float* values, float* keys, int* results, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int result = binarySearch(keys[idx], values, 0, n - 1);
    results[idx] = result; // Out-of-bounds write here
}
