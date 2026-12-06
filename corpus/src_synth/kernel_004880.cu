// task: Binary search `float` array for first element less than target
// injection_type: war_data_race

// args:   arr: input float array, size: array size, target: search target
// bounds: 0 <= size <= 2^31-1, -FLT_MAX <= arr[i] <= FLT_MAX, -FLT_MAX <= target <= FLT_MAX
// launch: grid stride loop, block size 1

#include <cuda_runtime.h>

__device__ int binary_search(float* arr, long long size, float target) {
    long long left = 0;
    long long right = size - 1;
    while (left <= right) {
        long long mid = (left + right) / 2;
        if (arr[mid] < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    return left;
}

extern "C" __global__ void kernel_entry(float* arr, long long size, float target, float* result) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        int idx = binary_search(arr + index, size - index, target);
        // Removed __syncthreads()
        result[index] = arr[index + idx]; // Potential WAR race here
    }
}
