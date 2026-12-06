// task: Batched GEMM with bias and ReLU, C=A*B+D, float32.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: input matrix 1 (float*), B: input matrix 2 (float*), C: output matrix (float*), D: bias vector (float*), M: number of rows in A and C, N: number of columns in B and C, K: number of columns in A and rows in B
// bounds: A, B, C, D are not null, 0 < M <= 1024, 0 < N <= 1024, 0 < K <= 1024
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N

__device__ float relu(float x) {
    return max(x, 0.0f);
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, const float* D, int M, int N, int K) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    long long col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    float result = 0.0f;
    for (int k = 0; k < K; ++k) {
        long long idxA = row * K + k;
        long long idxB = k * N + col + 1; // Shift index by +1
        result += A[idxA] * B[idxB];
    }

    long long idxC = row * N + col;
    C[idxC] = relu(result + D[col]);
}
