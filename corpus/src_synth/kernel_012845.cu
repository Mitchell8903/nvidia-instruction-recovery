// task: Matrix element-wise multiply (C[m,n]=A[m,n]*B[m,n])
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix A of size m x n
//         B - input matrix B of size m x n
//         C - output matrix C of size m x n
// bounds: 0 <= i < m, 0 <= j < n
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= n

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int m, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < m && j < n) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        C[i * n + j] = A[i * n + j] * B[i * n + j];
    }
}
