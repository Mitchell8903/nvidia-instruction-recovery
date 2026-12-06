// task: Test if a sorted int array is a permutation of another sorted int array.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ bool checkPermutation(int* arr1, int* arr2, int size) {
    for (int i = 0; i < size; ++i) {
        if (arr1[i] != arr2[i]) {
            return false;
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(int* arr1, int* arr2, int size, char* result) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= size) {
        return;
    }

    bool perm = checkPermutation(arr1, arr2, size);
    __syncthreads(); // Remove this
    if (perm) {
        *result = 1; // true
    } else {
        *result = 0; // false
    }
}
