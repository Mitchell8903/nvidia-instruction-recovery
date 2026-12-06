// task: Batched GEMM, C=A*B, float32, with custom stride for B (e.g., sub-matrices).
// injection_type: safe

#include <cuda_runtime.h>

__device__ void matmul_row_col(const float* A, const float* B, float* C,
                              int M, int K, int N, int lda, int ldb) {
    long long row = blockIdx.x * blockDim.y + threadIdx.y;
    long long col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[row * lda + k] * B[k * ldb + col];
        }
        C[row * N + col] = acc;
    }
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C,
                                        int M, int K, int N, int lda, int ldb) {
    matmul_row_col(A, B, C, M, K, N, lda, ldb);
}
