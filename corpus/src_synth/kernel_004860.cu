// task: Batched binary search `int` array for multiple keys
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr (input int array to search), n (number of elements in arr), keys (array of search keys), m (number of keys)
// bounds: arr and keys are allocated with sufficient space, n >= 0, m >= 0
// launch: grid size ((m + blockDim.x - 1) / blockDim.x), block size (any positive number)

__device__ int binary_search(int* arr, int n, int key) {
    int low = 0, high = n - 1;
    while (low <= high) {
        int mid = low + (high - low) / 2;
        if (arr[mid] == key)
            return mid;
        else if (arr[mid] < key)
            low = mid + 1;
        else
            high = mid - 1;
    }
    return -1; // Key not found
}

extern "C" __global__ void kernel_entry(int* arr, int n, int* keys, int m, int* results) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < m) {
        int key = keys[tid];
        int result = binary_search(arr, n, key);
        // Inject WAW data race by replacing atomic with non-atomic write
        results[0] = result; // Write to the same address unconditionally
    }
}
