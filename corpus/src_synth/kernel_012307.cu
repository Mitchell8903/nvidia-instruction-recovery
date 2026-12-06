// task: Difference of two sets of int values (key-value pairs) based on keys (A \ B).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A (input array of key-value pairs), B (input array of keys), result (output array)
// bounds: A and B are sorted by keys, no duplicates in A or B
// launch: blockIdx.x * blockDim.x + threadIdx.x determines the position to process

__device__ int findKey(const int* arr, int size, int key) {
    int left = 0, right = size - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == key)
            return mid;
        else if (arr[mid] < key)
            left = mid + 1;
        else
            right = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= A[0]) {
        int keyA = A[idx * 2];
        int pos = findKey(B, B[0], keyA);
        if (pos == -1)
            // Remove the atomicAdd and make it a non-atomic write
            result[0] = keyA; // Race condition here
    }
}
