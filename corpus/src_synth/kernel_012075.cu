// task: Cardinality of a sorted short array, optimized for small value ranges.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to the sorted short array, n: Number of elements in the array
// bounds: The array is sorted and contains no more than 32768 elements.
// launch: Any grid/block configuration that fits within the memory constraints.

__device__ __forceinline__ int binary_search(short* arr, short target, long long left, long long right) {
    while (left < right) {
        long long mid = (left + right) / 2;
        if (arr[mid] < target) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    return left;
}

extern "C" __global__ void kernel_entry(short* input, int n, short* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    short value = input[idx];
    __syncthreads(); // Add a synchronization barrier here
    long long pos = binary_search(input, value, 0, n);
    output[idx] = pos;
}
