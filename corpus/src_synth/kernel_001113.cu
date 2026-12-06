// task: Batched GEMM, C=A*B, float32, with custom memory alignment.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    float alpha,
    float beta
) {
    // args:   A - input matrix, B - input matrix, C - output matrix, M - rows of A and C, N - cols of B and C, K - inner dimension, alpha - scale for A*B, beta - scale for C
    // bounds: M > 0, N > 0, K > 0, A[tx + i*lda] is valid for i < M, B[i + k*ldb] is valid for i < K and k < N, C[ty + j*ldc] is valid for j < N
    // launch: (M/32+1) x (N/32+1) x 1

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    __shared__ float A_shared[32][32];
    __shared__ float B_shared[32][32];

    int row = blockIdx.y * blockDim.y + ty;
    int col = blockIdx.x * blockDim.x + tx;

    float C_value = 0.0f;

    for (int k = 0; k < K; k += 32) {
        if (row < M && k + tx < K) A_shared[ty][tx] = A[row * M + k + tx];
        else A_shared[ty][tx] = 0.0f;

        if (col < N && k + ty < K) B_shared[ty][tx] = B[(k + ty) * N + col];
        else B_shared[ty][tx] = 0.0f;

        __syncthreads();

        for (int kk = 0; kk < 32; ++kk) {
            C_value += A_shared[ty][kk] * B_shared[kk][tx];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        // WAW race introduced here: two threads may write to the same address
        float C_old = C[row * N + col];
        C[row * N + col] = alpha * C_value + beta * C_old;
    }
}
