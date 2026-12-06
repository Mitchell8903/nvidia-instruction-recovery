// task: Linear search `int8_t` array for first occurrence
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   haystack [input int8_t array to search], needle [target value to find], size [number of elements in haystack]
// bounds: size > 0, haystack and needle are valid pointers within bounds
// launch: any grid/block size

__device__ int linear_search(int8_t* haystack, int8_t needle, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size && haystack[idx] == needle) {
        return idx;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int8_t* haystack, int8_t needle, int* result, int size) {
    int found_idx = linear_search(haystack, needle, size);
    *result = found_idx; // Remove __syncthreads() to introduce WAR race
}
