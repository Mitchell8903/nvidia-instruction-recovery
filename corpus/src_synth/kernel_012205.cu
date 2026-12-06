// task: Test if two sorted `int8` sets are subsets of each other.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a (input), b (input), a_size (input), b_size (input)
// bounds: 0 <= a[i] < 256, 0 <= b[i] < 256, a_size and b_size are positive integers
// launch: gridDim.x * blockDim.x >= max(a_size, b_size)

__device__ bool binary_search(const int8_t* array, int size, int key) {
    int low = 0;
    int high = size - 1;
    while (low <= high) {
        int mid = low + (high - low) / 2;
        if (array[mid] == key) {
            return true;
        } else if (array[mid] < key) {
            low = mid + 1;
        } else {
            high = mid - 1;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(const int8_t* a, const int8_t* b, int a_size, int b_size, bool* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < b_size) {
        *result = binary_search(a, a_size, b[idx]); // Remove the if (threadIdx.x == 0) guard
    }
}
