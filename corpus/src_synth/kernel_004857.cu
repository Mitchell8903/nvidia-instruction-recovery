// task: Binary search `double` array for upper bound
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   double *array - input sorted array of doubles
// bounds: array is sorted in ascending order, length > 0
// launch: grid-stride loop with any number of blocks and threads

__device__ int binary_search_upper_bound(double *array, double target, int length) {
    int left = 0;
    int right = length - 1;
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (array[mid] <= target) {
            left = mid + 1; // out-of-bounds read here
        } else {
            right = mid;
        }
    }
    return left;
}

extern "C" __global__ void kernel_entry(double *array, double *targets, int *results, int length, int num_targets) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_targets) {
        results[tid] = binary_search_upper_bound(array, targets[tid], length);
    }
}
