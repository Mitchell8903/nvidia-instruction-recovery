// task: Check if an int element is a member of a sorted int array, returning its index if found.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int binary_search(const int* data, int target, int size) {
    int lo = 0;
    int hi = size - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (data[mid] == target)
            return mid;
        else if (data[mid] < target)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return -1; // not found
}

extern "C" __global__ void kernel_entry(const int* data, int target, int size, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        result[idx] = binary_search(data, target, size);
    }
    result[idx + 1] = -2; // out-of-bounds write
}
