// task: Membership test for a value with heterogeneous data types in a sorted array.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   value (int): The value to search for
// bounds: arr must be sorted and contain elements of type int
// launch: any valid grid/block size that fits within memory limits

__device__ bool binarySearch(int value, const int* arr, long long start, long long end) {
    while (start <= end) {
        long long mid = start + (end - start) / 2;
        if (arr[mid] == value) {
            return true;
        } else if (arr[mid] < value) {
            start = mid + 1;
        } else {
            end = mid - 1;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(int value, const int* arr, long long size, bool* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        result[idx] = binarySearch(value, arr, 0, size); // Vulnerability: out-of-bounds read
    }
}
