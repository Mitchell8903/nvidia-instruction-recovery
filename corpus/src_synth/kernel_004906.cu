// task: Batched exponential search `int` arrays for multiple targets
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input (input array of integers), size (size of input array), targets (target values to search for), output (output array to store results), num_targets (number of target values)
// bounds: 0 <= i < size, 0 <= j < num_targets
// launch: gridDim.x * blockDim.x >= num_targets

__device__ int binary_search(int* arr, int left, int right, int target) {
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] < target)
            left = mid + 1;
        else
            right = mid;
    }
    return arr[left] == target ? left : -1;
}

extern "C" __global__ void kernel_entry(int* input, int size, int* targets, int* output, int num_targets) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_targets) {
        int target = targets[index];
        int result = binary_search(input, 0, size - 1, target);
        output[index] = result; // out-of-bounds READ here: using `size` instead of `size-1`
    }
}
