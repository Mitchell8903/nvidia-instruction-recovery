// task: Binary search `float` array on a pre-sorted column of a matrix
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* matrix, float target, int rows, int cols, int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows) return;

    int left = 0;
    int right = cols; // Change to cols instead of cols - 1
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (matrix[idx * cols + mid] == target) { // No change here
            result[idx] = mid;
            return;
        } else if (matrix[idx * cols + mid] < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    result[idx] = -1;
}
