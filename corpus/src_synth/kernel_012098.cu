// task: Check if a long long element is a member of a sorted long long array with binary search.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const long long* array, const long long* target, int* result, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    long long value = target[idx];
    int left = 0;
    int right = size - 1;

    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (array[mid] == value) {
            result[idx] = 1; // Element found
            return;
        } else if (threadIdx.x % 2 == 0 && array[mid] < value) {
            left = mid + 1;
        } else if (threadIdx.x % 2 != 0 && array[mid] > value) {
            right = mid - 1;
        }
    }

    result[idx] = 0; // Element not found
}
