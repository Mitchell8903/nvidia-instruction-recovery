// task: Difference of two fixed-size int arrays using bitwise operations.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr1: pointer to first input array, arr2: pointer to second input array, result: pointer to output array
// bounds: arr1 and arr2 must have the same size, result must be large enough to hold the difference
// launch: grid stride loop with block size of at least 256

__device__ int bitwise_diff(int a, int b) {
    return a ^ b;
}

extern "C" __global__ void kernel_entry(const int* arr1, const int* arr2, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check removed
    result[idx] = bitwise_diff(arr1[idx], arr2[idx]);
}
