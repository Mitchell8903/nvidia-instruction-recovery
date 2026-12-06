// task: Binary search `int` array for first occurrence of a value, even if duplicates exist
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* arr, int size, int target, int* result) {
    // args:   arr - input array, size - size of array, target - value to search for, result - output index or -1 if not found
    // bounds: 0 <= size, 0 <= target
    // launch: grid stride loop, linear index from 0 to size-1

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }

    if (arr[idx] == target) {
        *result = idx;  // Non-atomic write
        __syncthreads();
        for (long long i = idx - 1; i >= 0; --i) {
            if (arr[i] != target) {
                break;
            }
            atomicMin(result, i);
        }
        __syncthreads();
    }

    __syncthreads();
}
