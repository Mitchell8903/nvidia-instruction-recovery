// task: Membership test for an int key in a sorted array of key-value pairs.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   keys: input array of keys, values: output array of values, n: number of elements in the arrays, key_to_find: the key to search for
// bounds: 0 <= i < n
// launch: grid-stride loop, each block handles a contiguous range of indices

__device__ int binary_search(int* keys, int left, int right, int key) {
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (keys[mid] == key)
            return mid;
        else if (keys[mid] < key)
            left = mid + 1;
        else
            right = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* keys, int* values, int n, int key_to_find) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= n)
        return;

    int result = binary_search(keys, 0, n - 1, key_to_find);
    if (result != -1) {
        values[0] = 1; // Key found
    } else {
        values[0] = 0; // Key not found
    }
}
