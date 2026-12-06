// task: Batched GEMM, C=A*B, float32, with B transposed.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix in row-major order, MxK
//         B - input matrix in column-major order, KxN
//         C - output matrix in row-major order, MxN
// bounds: M >= 1, N >= 1, K >= 1
// launch: blocks (M/32+1) x (N/32+1), threads 32x32

__device__ float matmul(int i, int j, const float* A, const float* B, int M, int K, int N) {
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[i * K + k] * B[j * K + k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        C[row * N + col] = matmul(row, col, A, B, M, K, N);
    }
}
