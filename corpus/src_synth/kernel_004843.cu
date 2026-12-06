// task: Linear search `int` array for first occurrence in a circular buffer
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_array - input int array, d_size - size of the array, d_value - value to search for, d_result - output index where the value is found or -1 if not found
// bounds: d_size > 0, d_result >= -1
// launch: grid-stride loop with block size 256

__device__ int linear_search(int* array, long long size, int value) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        if (array[idx] == value) {
            return idx;
        }
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* d_array, long long d_size, int d_value, int* d_result) {
    *d_result = linear_search(d_array, d_size, d_value);
}
