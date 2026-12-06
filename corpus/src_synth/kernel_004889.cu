// task: Binary search `int` array to find approximate match within a tolerance
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input array to search, n - number of elements, target - value to find, tolerance - allowed deviation from target
// bounds: arr must be non-empty, n > 0
// launch: grid-stride loop over the array

__device__ int binary_search(int* arr, int left, int right, int target, float tolerance) {
    while (left <= right) {
        int mid = (left + right) / 2;
        if (arr[mid] - target < -tolerance) {
            left = mid + 1;
        } else if (target - arr[mid] < -tolerance) {
            right = mid - 1;
        } else {
            return mid;
        }
    }
    return -1; // not found within tolerance
}

extern "C" __global__ void kernel_entry(int* arr, int n, float target, float tolerance, int* results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    int result = binary_search(arr, 0, n - 1, arr[idx], tolerance);
    results[idx] = result;
}
