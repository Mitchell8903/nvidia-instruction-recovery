// task: Binary search `int` array with custom comparator for absolute difference
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   int* data - input array to search
//         int target - value to find
//         int* indices - output array of indices where target is found
//         int n - size of the input array
// bounds: n > 0, data must be initialized, indices must be allocated with space for at least n elements
// launch: grid-stride loop, each block searches a subarray

extern "C" __global__ void kernel_entry(int* data, int target, int* indices, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int left = 0, right = n - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (data[mid] == target || abs(data[mid] - target) < abs(data[left] - target)) {
            indices[idx] = mid; // Missing __syncthreads() here
            return;
        } else if (abs(data[mid] - target) < abs(data[right] - target)) {
            right = mid - 1;
        } else {
            left = mid + 1;
        }
    }

    // If not found, set to -1
    indices[idx] = -1;
}
