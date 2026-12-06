// task: Transpose 2D matrix (C_mn = A_nm), float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix m x n, C - output matrix n x m
// bounds: None
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= n

__device__ float fetch(float* A, int row, int col, int lda) {
    return A[row + col * lda];
}

__device__ void store(float* C, int row, int col, float value, int ldc) {
    C[row * ldc + col] = value;  // Removed if (threadIdx.x == 0)
}

extern "C" __global__ void kernel_entry(float* A, float* C, int m, int n, int lda, int ldc) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        store(C, col, row, fetch(A, row, col, lda), ldc);
    }
}
