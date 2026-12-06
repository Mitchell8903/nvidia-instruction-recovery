// task: Check if a `float` element is a member of a sorted `float` array, optimized for cache.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x (element to search), arr (sorted array), n (array size)
// bounds: 0 <= n, arr is sorted in ascending order
// launch: grid-stride loop with shared memory

__device__ bool binarySearchShared(float x, const float* __restrict__ arr, int n) {
    extern __shared__ float s_arr[];

    // Load elements into shared memory
    int tid = threadIdx.x;
    if (tid < n) {
        s_arr[tid] = arr[tid];
    }
    // Removed: __syncthreads();

    // Binary search in shared memory
    int left = 0, right = n - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (s_arr[mid] == x) {
            return true;
        } else if (s_arr[mid] < x) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(float x, const float* __restrict__ arr, int n, bool* result) {
    *result = binarySearchShared(x, arr, n);
}
