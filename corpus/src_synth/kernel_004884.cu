// task: Binary search `float` array for first occurrence of a value, even if duplicates exist
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* array, float target, int size, int* result) {
    __shared__ float sharedArray[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        sharedArray[tid] = array[idx];
    } else {
        sharedArray[tid] = -1.0f; // Sentinel value
    }

    int left = 0;
    int right = blockDim.x * gridDim.x - 1;

    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (sharedArray[tid] < target) {
            left = mid + 1;
        } else if (sharedArray[tid] > target) {
            right = mid - 1;
        } else {
            // Found the target, but check for first occurrence
            while (mid > 0 && sharedArray[mid - 1] == target) {
                mid--;
            }
            *result = mid + blockIdx.x * blockDim.x + threadIdx.x;
            return; // Early exit to avoid race conditions
        }
    }

    if (tid == 0) {
        *result = -1; // Target not found
    }
}
