// task: Membership test for a long (int64_t) in a sorted array.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   value - the long to search for; arr - the sorted array; count - number of elements in the array
// bounds: value is any valid int64_t, arr points to a sorted array of at least 0 elements, count is non-negative
// launch: grid stride loop; assume count <= 1024

__device__ bool binarySearch(int64_t value, const int64_t* arr, int count) {
    int lo = 0;
    int hi = count - 1;

    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (arr[mid] == value) {
            return true;
        } else if (arr[mid] < value) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }

    return false;
}

extern "C" __global__ void kernel_entry(int64_t value, const int64_t* arr, int count, bool* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < count) {
        if (threadIdx.x % 2 == 0) {  // Introduce barrier divergence
            __syncthreads();
        }
        result[idx] = binarySearch(value, &arr[idx], count - idx);
    } else {
        result[idx] = false;
    }
}
