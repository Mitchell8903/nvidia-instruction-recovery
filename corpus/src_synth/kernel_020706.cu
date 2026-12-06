// task: GEMM (C=A*B) with B transposed (NN variant, B is stored column-major)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix A in row-major order, B - input matrix B in column-major order, C - output matrix C in row-major order
// bounds: A[i][j] is valid for 0 <= i < M and 0 <= j < N; B[j][k] is valid for 0 <= j < N and 0 <= k < K; C[i][k] is valid for 0 <= i < M and 0 <= k < K
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= K, blockDim.x == blockDim.y

__device__ float gemm_nn_element(int i, int j, const float* A, const float* B, int lda, int ldb) {
    float sum = 0.0f;
    for (int k = 0; k < lda; ++k) {
        sum += A[i * lda + k] * B[j * ldb + k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int M, int N, int K, int lda, int ldb) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < K) {
        C[row * K + col] = gemm_nn_element(row, col, A, B, lda, ldb);
    }
}
