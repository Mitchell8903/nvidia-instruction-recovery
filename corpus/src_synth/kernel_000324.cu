// task: GEMM (float) C=A*B, using shared memory for A and B tiles
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, B - input matrix, C - output matrix
// bounds: A is MxK, B is KxN, C is MxN
// launch: (M+255)/256 * (N+255)/256 blocks with each block of 32x32 threads

__device__ void gemmTile(float *A, float *B, float *C, int M, int N, int K) {
    __shared__ float As[32][32];
    __shared__ float Bs[32][32];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int aBegin = K * by;
    int aEnd   = aBegin + M - 1;
    int aStep  = 32;
    int bBegin = K * tx;
    int bEnd   = bBegin + N - 1;
    int bStep  = 32;

    float Cvalue = 0.0f;

    for (int a = aBegin, b = bBegin; a <= aEnd; a += aStep, b += bStep) {
        if (a < M && tx < K) As[ty][tx] = A[a + M * tx];
        else                As[ty][tx] = 0.0f;

        if (b < N && ty < K) Bs[ty][tx] = B[b + N * ty];
        else                Bs[ty][tx] = 0.0f;

        // Removed __syncthreads() here

        for (int k = 0; k < K; ++k) {
            Cvalue += As[ty][k] * Bs[k][tx];
        }

        __syncthreads();
    }

    int c = by * N + tx;
    if (c < M * N) C[c] = Cvalue;
}

extern "C" __global__ void kernel_entry(float *A, float *B, float *C, int M, int N, int K) {
    gemmTile(A, B, C, M, N, K);
}
