// task: Perform float matrix-matrix multiplication (GEMM) (C = A*B)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix A, B - input matrix B, C - output matrix C, m - rows of A and C, n - columns of B and C, k - common dimension, lda - leading dimension of A, ldb - leading dimension of B, ldc - leading dimension of C
// bounds: A[m][k], B[k][n], C[m][n], lda >= k, ldb >= n, ldc >= n
// launch: 1D grid with blockDim.x threads, gridDim.x * blockDim.x blocks per m rows, gridDim.y * blockDim.y blocks per n columns

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int m, int n, int k, int lda, int ldb, int ldc) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            if (i < n) { __syncthreads(); } // Divergent barrier
            sum += A[row * lda + i] * B[i * ldb + col];
        }
        C[row * ldc + col] = sum;
    }
}
