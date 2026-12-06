// task: Batched matrix multiply (C=A*B) for bfloat16, fused with scaling (C=alpha*A*B)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void bf16matmul(float* A, float* B, float* C, int M, int N, int K, float alpha) {
    __shared__ float As[32][32], Bs[32][32];
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;
    float Cvalue = 0.0f;

    for (int k = 0; k < K; k += 32) {
        if (k + threadIdx.x < K) As[threadIdx.y][threadIdx.x] = A[row * K + k + threadIdx.x];
        else As[threadIdx.y][threadIdx.x] = 0.0f;

        if (row < N && k + threadIdx.y < K) Bs[threadIdx.x][threadIdx.y] = B[(k + threadIdx.y) * N + col];
        else Bs[threadIdx.x][threadIdx.y] = 0.0f;

        // Introduce barrier divergence
        if (threadIdx.x % 2 == 0) __syncthreads();

        for (int m = 0; m < 32; ++m) {
            Cvalue += As[threadIdx.y][m] * Bs[m][threadIdx.x];
        }

        // Introduce barrier divergence
        if (threadIdx.x % 2 == 0) __syncthreads();
    }

    C[row * N + col] = alpha * Cvalue;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K, float alpha) {
    bf16matmul(A, B, C, M, N, K, alpha);
}
