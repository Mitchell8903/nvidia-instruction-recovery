// task: Exponential search `int` array for exact match
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr: input int array; n: number of elements in arr; target: value to search for
// bounds: 0 <= n, arr is sorted in ascending order
// launch: grid-stride loop, block size 1, variable grid size

__device__ int binary_search(int* arr, int left, int right, int target) {
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == target)
            return mid;
        else if (arr[mid] < target)
            left = mid + 1;
        else
            right = mid;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* arr, int n, int target, int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    int res = binary_search(arr, 0, n - 1, target);
    // Removed __syncthreads()
    if (res == idx)
        result[idx] = 1;
    else
        result[idx] = 0;
}
