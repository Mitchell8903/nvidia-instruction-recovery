// task: Binary search `double` array for lower bound
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int binary_search_lower_bound(double* arr, double target, int left, int right) {
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] < target) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    return left;
}

extern "C" __global__ void kernel_entry(double* arr, double* targets, int* results, int size, int num_targets) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_targets) {
        int target = targets[tid];
        // Injected out-of-bounds read
        results[tid] = binary_search_lower_bound(arr, target, 0, size + 1);  // Shift upper bound by +1
    }
}
