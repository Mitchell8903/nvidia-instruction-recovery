// task: Batched GEMM with ReLU activation, C=A*B, float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix of size MxK, B - input matrix of size KxN, C - output matrix of size MxN, strideA - row stride of A, strideB - row stride of B, strideC - row stride of C, M - number of rows in A and C, N - number of columns in B and C, K - number of columns in A and rows in B
// bounds: A[0:M*K], B[0:K*N], C[0:M*N], strideA >= K, strideB >= N, strideC >= N
// launch: 1D grid with M blocks, each block with N threads

__device__ float relu(float x) {
    return max(x, 0.0f);
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int strideA, int strideB, int strideC, int M, int N, int K) {
    long long row = blockIdx.x * blockDim.y + threadIdx.y;
    long long col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            int aIdx = row * strideA + k;
            int bIdx = k * strideB + col;
            sum += A[aIdx] * B[bIdx];
        }
        C[row * strideC + col] = relu(sum);
    }
}
