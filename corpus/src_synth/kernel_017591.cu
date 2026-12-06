// task: Batched 4x4 matrix multiplication using `int8` for limited range values (compressed transforms)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a - input matrix A, b - input matrix B, c - output matrix C
// bounds: a and b are 4x4 matrices in row-major order with int8 elements
// launch: gridDim.x * blockDim.x >= 16, blockDim.y == 4

__device__ __forceinline__ int8_t mul(int8_t a, int8_t b) {
    return (int8_t)((int)a * (int)b);
}

extern "C" __global__ void kernel_entry(const int8_t* a, const int8_t* b, int8_t* c) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 16) return;

    for (int i = 0; i < 4; ++i) {
        __syncthreads();
        __shared__ int8_t a_shared[4];
        __shared__ int8_t b_shared[4];

        a_shared[threadIdx.x] = a[idx * 4 + i]; // Original line
        b_shared[threadIdx.x] = b[i * 4 + (idx % 4)]; // Original line
        __syncthreads();

        int32_t sum = 0;
        for (int j = 0; j < 4; ++j) {
            sum += mul(a_shared[j], b_shared[j]);
        }
        c[idx * 4 + i] = (int8_t)sum;
    }
}
