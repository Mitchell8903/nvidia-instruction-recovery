// task: Binary search `float` array for `k` largest elements' lower bound index
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* arr - input array of floats
//         int n      - number of elements in the array
//         int k      - number of largest elements to find
// bounds: 0 <= n <= MAX_INT
// launch: threads per block: [1, MAX_THREADS_PER_BLOCK]
//         blocks per grid: [1, MAX_BLOCKS_PER_GRID]

__device__ __forceinline__ int binarySearch(float* arr, int i, float target) {
    int left = 0;
    int right = i; // Change to <= n
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == target) {
            return mid;
        } else if (arr[mid] < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    return left;
}

extern "C" __global__ void kernel_entry(float* arr, int n, int k, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int targetIndex = binarySearch(arr, idx, arr[idx]);
    if (targetIndex < k) {
        result[idx] = targetIndex;
    } else {
        result[idx] = -1; // Not enough elements to find k largest
    }
}
