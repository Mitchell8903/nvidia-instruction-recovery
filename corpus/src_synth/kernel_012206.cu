// task: Union of two fixed-size int arrays using bit-parallel operations (assuming small values).
// injection_type: safe

#include <cuda_runtime.h>

__device__ __forceinline__ void unionArrays(int *result, const int *array1, const int *array2, int size) {
    for (int i = 0; i < size; ++i) {
        result[i] = array1[i] | array2[i];
    }
}

extern "C" __global__ void kernel_entry(int *result, const int *array1, const int *array2, int size) {
    unionArrays(result + blockIdx.x * blockDim.x, array1 + blockIdx.x * blockDim.x, array2 + blockIdx.x * blockDim.x, blockDim.x);
}
