// task: Sparse matrix-matrix multiplication (CSR x DENSE, float, C=A*B, with shared memory for C, block-wise)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void matmul_block(float* A_d, float* B_d, float* C_s, int M, int K, int N, int lda, int ldb) {
    __shared__ float A_s[32][32];
    __shared__ float B_s[32][32];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float C_val = 0.0f;

    for (int k = 0; k < K / 32; ++k) {
        if (row < M && k * 32 + threadIdx.x < K) A_s[threadIdx.y][threadIdx.x] = A_d[row * lda + k * 32 + threadIdx.x];
        else A_s[threadIdx.y][threadIdx.x] = 0.0f;

        if (col < N && k * 32 + threadIdx.y < K) B_s[threadIdx.x][threadIdx.y] = B_d[(k * 32 + threadIdx.y) * ldb + col];
        else B_s[threadIdx.x][threadIdx.y] = 0.0f;

        if (threadIdx.x % 2 == 0) __syncthreads(); // Introduce barrier divergence

        for (int j = 0; j < 32; ++j) {
            C_val += A_s[threadIdx.y][j] * B_s[j][threadIdx.x];
        }

        if (threadIdx.x % 2 == 1) __syncthreads(); // Introduce barrier divergence
    }

    if (row < M && col < N) C_s[row * N + col] = C_val;
}

extern "C" __global__ void kernel_entry(float* A_d, float* B_d, float* C_s, int M, int K, int N, int lda, int ldb) {
    matmul_block(A_d, B_d, C_s, M, K, N, lda, ldb);
}
