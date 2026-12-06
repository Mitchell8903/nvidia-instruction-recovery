// task: Matrix-matrix multiply (C=A*B) where C is a submatrix of a larger matrix float
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix A, B - input matrix B, C - output matrix C, lda - leading dimension of A, ldb - leading dimension of B, ldc - leading dimension of C, m - number of rows in C, n - number of columns in C, k - inner loop size
// bounds: 0 <= m <= max(A) <= lda, 0 <= n <= max(B) <= ldb, 0 <= k <= min(lda, ldb)
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= n

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int lda, int ldb, int ldc, int m, int n, int k) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            sum += A[row * lda + i] * B[i * ldb + col];
        }
        C[row * ldc + col] = sum;
    }
}
