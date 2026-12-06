// task: Warp-level binary search `int` array in shared memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr[] - input array, key - target value, result[0] - output index
// bounds: arr must be at least 32 elements long
// launch: gridDim.x * blockDim.x >= 32

__device__ int warp_binary_search(int* arr, int key) {
    __shared__ int shared_arr[32];
    int idx = threadIdx.x;
    if (idx < 32) {
        shared_arr[idx] = arr[idx];
    }
    __syncthreads();

    int low = 0;
    int high = 31;
    while (low <= high) {
        int mid = low + (high - low) / 2;
        if (threadIdx.x % 2 == 0 && shared_arr[mid] == key) { // Injected divergence
            return mid;
        } else if (shared_arr[mid] < key) {
            low = mid + 1;
        } else {
            high = mid - 1;
        }
    }
    return -1; // Not found
}

extern "C" __global__ void kernel_entry(int* arr, int key, int* result) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 32 && idx < gridDim.x * blockDim.x) {
        result[idx] = warp_binary_search(arr + idx, key);
    }
}
