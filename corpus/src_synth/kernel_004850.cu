// task: Binary search `long long` array for exact match
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arr: input array to search, value: value to find, result: output index if found, size: number of elements in array
// bounds: arr is a valid pointer to at least 'size' elements, 0 <= value < 2^63, size > 0
// launch: grid-stride loop with 1 block and as many threads as there are elements

__device__ long long binary_search(long long* arr, long long value, int size) {
    long long start = blockIdx.x * blockDim.x + threadIdx.x;
    if (start >= size) return -1;

    long long left = 0;
    long long right = size - 1;

    while (left <= right) {
        __syncthreads(); // Removed syncthreads here
        long long mid = left + (right - left) / 2;
        if (arr[mid] == value) {
            return mid;
        } else if (arr[mid] < value) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    return -1;
}

extern "C" __global__ void kernel_entry(long long* arr, long long value, int* result, int size) {
    *result = binary_search(arr, value, size);
}
