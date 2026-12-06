// task: Matrix element-wise logical AND (C[m,n]=A[m,n] && B[m,n]) for boolean-like int8
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ bool i8_to_bool(int8_t value) {
    return value != 0;
}

extern "C" __global__ void kernel_entry(
    const int8_t* A,
    const int8_t* B,
    int8_t* C,
    size_t width,
    size_t height
) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        bool a = i8_to_bool(A[row * width + col]);
        bool b = i8_to_bool(B[row * width + col]);

        C[row * width + col] = static_cast<int8_t>(a && b);
    }
}
