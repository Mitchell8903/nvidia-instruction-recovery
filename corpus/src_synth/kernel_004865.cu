// task: Binary search `int` array using texture memory for input
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_array - input int array; d_result - output result; x - search value
// bounds: d_array is not empty, d_result is allocated with size 1
// launch: grid stride loop

__device__ bool binarySearch(const int* __restrict__ array, int left, int right, int x) {
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (array[mid] == x)
            return true;
        else if (array[mid] < x)
            left = mid + 1;
        else
            right = mid;
    }
    return false;
}

extern "C" __global__ void kernel_entry(const int* d_array, bool* d_result, int x) {
    *d_result = binarySearch(d_array, 0, gridDim.x * blockDim.x + 1, x); // Out-of-bounds write
}
