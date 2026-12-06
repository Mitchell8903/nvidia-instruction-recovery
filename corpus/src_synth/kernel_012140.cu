// task: Cartesian product of two int arrays, writing pairs to global memory.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int clamp(int value, int min, int max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(const int* arr1, const int* arr2, int* output, int size1, int size2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(size1) * size2) {
        int i = idx / size2;
        int j = idx % size2;
        output[idx] = arr1[i] * 1000 + arr2[j]; // Injection: remove bounds guard on read
    }
}
