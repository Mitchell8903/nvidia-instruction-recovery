// task: Matrix element-wise logical OR (C[m,n]=A[m,n] || B[m,n]) for boolean-like int8
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ bool int8_to_bool(int8_t value) {
    return value != 0;
}

__device__ int8_t bool_to_int8(bool value) {
    return value ? 1 : 0;
}

extern "C" __global__ void kernel_entry(
    const int8_t* A, int8_t* C, int width, int height
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= width * height) { // Change from '<' to '<='
        int row = idx / width;
        int col = idx % width;
        bool result = int8_to_bool(A[row * width + col]) || int8_to_bool(C[row * width + col]);
        C[row * width + col] = bool_to_int8(result);
    }
}
