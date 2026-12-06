// task: Binary search `int` array on a pre-sorted column of a matrix
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int binary_search(int* arr, int left, int right, int target) {
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == target) {
            return mid;
        } else if (arr[mid] < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    return -1; // Target not found
}

extern "C" __global__ void kernel_entry(int* matrix, int width, int height, int target, int* results) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= height) return;

    const int col = 0; // Pre-sorted column index
    int left = 0;
    int right = width - 1;

    int result = binary_search(&matrix[row * width], left, right, target);
    results[row] = result;
}
