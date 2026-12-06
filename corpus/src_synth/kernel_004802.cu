// task: Linear search `float` array for last occurrence
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int linear_search_last(float* arr, float target, int size) {
    int index = -1;
    for (int i = 0; i <= size; ++i) { // Out-of-bounds write here
        if (arr[i] == target) {
            index = i;
        }
    }
    return index;
}

extern "C" __global__ void kernel_entry(float* arr, float target, int size, int* result) {
    *result = linear_search_last(arr + blockIdx.x * blockDim.x, target, min(size - blockIdx.x * blockDim.x, blockDim.x));
}
