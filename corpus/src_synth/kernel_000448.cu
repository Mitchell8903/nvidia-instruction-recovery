// task: Matrix-matrix multiply (C=A*B+C) with int8 computation and int32 accumulation
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix a, B - input matrix b, C - output matrix c, lda - leading dimension of A, ldb - leading dimension of B, ldc - leading dimension of C, M - number of rows in A and C, N - number of columns in B and C, K - number of columns in A and rows in B
// bounds: A[lda*K], B[ldb*N], C[ldc*N]
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N
extern "C" __global__ void kernel_entry(const char* A, const char* B, int32_t* C, int lda, int ldb, int ldc, int M, int N, int K) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    long long col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    int32_t sum = 0;
    for (int k = 0; k < K; ++k) {
        char a_value = A[row * lda + k];
        char b_value = B[k * ldb + col];
        sum += static_cast<int32_t>(a_value) * b_value;
    }

    C[row * ldc + col + 1] += sum; // OOB write here
}
