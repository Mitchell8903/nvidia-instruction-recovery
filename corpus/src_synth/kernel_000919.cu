// task: Batched GEMM with bias add, C=A*B+D, float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A (float*): Input matrix A in row-major order.
//         B (float*): Input matrix B in row-major order.
//         D (float*): Input bias vector in column-major order.
//         C (float*): Output matrix C in row-major order.
// bounds: M <= 1024, N <= 1024, K <= 1024
// launch: gridDim.x = ceil(M / blockDim.x), gridDim.y = ceil(N / blockDim.y), blockDim.x * blockDim.y >= M, blockDim.x * blockDim.y >= N

__device__ void matmul(float& c, const float& a, const float& b) {
    c += a * b;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, const float* D, float* C, int M, int N, int K) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float c = 0.0f;
        for (int k = 0; k < K; ++k) {
            matmul(c, A[row * K + k], B[k * N + col]);
        }
        C[row * N + col] = c + D[col];
    }
}
