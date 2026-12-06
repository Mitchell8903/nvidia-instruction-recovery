// task: Binary search `struct {int key; float val;}` array by `key` field
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr (input array), n (number of elements), target (search key)
// bounds: 0 <= n <= 1024 * 1024, all keys in arr are unique, arr is sorted by key
// launch: gridDim.x * blockDim.x = 1024 * 1024

struct Item {
    int key;
    float val;
};

__device__ int binarySearch(Item* arr, int n, int target) {
    int left = 0;
    int right = n - 1;

    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid].key == target) {
            return mid;
        } else if (arr[mid].key < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    return -1; // Not found
}

extern "C" __global__ void kernel_entry(Item* arr, int n, int* results, int* targets, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < count) {
        // Remove the check to serialize writes
        results[idx] = binarySearch(arr, n, targets[idx]);
    }
}
