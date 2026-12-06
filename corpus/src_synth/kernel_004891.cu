// task: Binary search `int` array for `k` smallest elements' upper bound index
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int binary_search(int* arr, int size, int target) {
    int left = 0;
    int right = size - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    return left;
}

extern "C" __global__ void kernel_entry(int* arr, int size, int k, int* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < k) {
        int target = arr[idx];
        int upper_bound = binary_search(arr, size, target);
        // Vulnerability: out-of-bounds read
        result[idx] = arr[upper_bound];  // Change from arr[mid] to arr[upper_bound]
    }
}
