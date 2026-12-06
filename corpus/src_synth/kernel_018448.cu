// task: GEMM with shared memory tiling (half)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix, B - input matrix, C - output matrix, M - rows of A, N - cols of B, K - inner dimension, alpha - scalar, beta - scalar
// bounds: A[M][K], B[K][N], C[M][N]
// launch: grid dim (M/16+1) x (N/16+1), block dim 16x16

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K, float alpha, float beta) {
    const int m = blockIdx.y * 16 + threadIdx.y;
    const int n = blockIdx.x * 16 + threadIdx.x;

    if (m >= M || n >= N) return;

    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    float Csub = 0.0f;
    for (int k = 0; k < K; k += 16) {
        if (m < M && k + threadIdx.x < K) As[threadIdx.y][threadIdx.x] = A[m * K + k + threadIdx.x];
        if (n < N && k + threadIdx.y < K) Bs[threadIdx.x][threadIdx.y] = B[(k + threadIdx.y) * N + n];

        __syncthreads();

        for (int kk = 0; kk < 16; ++kk) {
            Csub += As[threadIdx.y][kk] * Bs[kk][threadIdx.x];
        }

        __syncthreads();
    }

    if (m < M && n < N) C[m * N + n] = alpha * Csub + beta * C[m * N + n];
}
