// task: Parallel binary search for `int` target in block-local sorted segments
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   sorted_data - pointer to block-local sorted array of integers
//         target    - the integer value to search for
// bounds: sorted_data must be non-empty
// launch: 1D grid with each thread searching one element

__device__ int binary_search(const int* sorted_data, int size, int target) {
    int left = 0;
    int right = size - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (sorted_data[mid] == target)
            return mid;
        else if (sorted_data[mid] < target)
            left = mid + 1;
        else
            right = mid - 1;
    }
    return -1; // Target not found
}

extern "C" __global__ void kernel_entry(int* sorted_data, int size, int target) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size)
        return;

    int result = binary_search(sorted_data + index, 1, target);
    // Store result or perform other operations
}
