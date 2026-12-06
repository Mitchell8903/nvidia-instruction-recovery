// task: Binary search `float` array for exact match
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input float array, n - size of array, target - float to find
// bounds: n > 0, arr is sorted in ascending order
// launch: block_size * grid_size >= n

__device__ int binary_search(const float* arr, long long start, long long end, float target) {
    while (start <= end) {
        long long mid = start + (end - start) / 2;
        if (arr[mid] == target)
            return mid;
        else if (arr[mid] < target)
            start = mid + 1;
        else
            end = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(const float* arr, long long n, float target, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        result[idx] = binary_search(arr, 0, n, target); // oob read: end is out of bounds
    } else {
        result[idx] = -1; // out-of-bounds case
    }
}
