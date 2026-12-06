// task: Binary search `int` array for upper bound
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int binary_search_upper_bound(int* data, int size, int target) {
    int left = 0;
    int right = size - 1;
    int result = -1;

    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (data[mid] == target) {
            result = mid;
            left = mid + 1; // Search in the upper half for the upper bound
        } else if (data[mid] < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    return result;
}

extern "C" __global__ void kernel_entry(int* data, int size, int* targets, int target_count, int* results) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < target_count) {
        int result = binary_search_upper_bound(data, size, targets[tid]);
        results[tid] = result; // Remove __syncthreads() to introduce the WAR race
    }
}
