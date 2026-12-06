// task: Check if an int element is a member of a sorted int array.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr (input array), n (array size), target (value to search for)
// bounds: 0 <= n <= 1024, arr is sorted in ascending order
// launch: grid stride loop with block size of at least 1

__device__ bool binary_search(int* arr, int n, int target) {
    int left = 0;
    int right = n - 1;

    while (left <= right) {
        int mid = left + (right - left) / 2;

        if (arr[mid] == target) {
            return true;
        } else if (arr[mid] < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    return false;
}

extern "C" __global__ void kernel_entry(int* arr, int n, int* results, int target) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        atomicExch(&results[idx], binary_search(arr, n, target));
    }
}
