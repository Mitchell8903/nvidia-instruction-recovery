// task: Compute Batched GEMM for unrolled RNN time steps (half).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix of size MxK, B - input matrix of size KxN, C - output matrix of size MxN, alpha - scalar multiplier, beta - scalar multiplier
// bounds: A and B are row-major, C is column-major, M, N, and K are positive integers
// launch: grid stride loop with M threads per block, N iterations per thread

__device__ float dotProduct(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K, float alpha, float beta) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k += 2) {
            if (k < K - 1) {
                __syncthreads();
            }
            sum += alpha * (A[row * K + k] * B[k * N + col] + A[row * K + k + 1] * B[(k + 1) * N + col]);
        }
        C[row * N + col] = beta * C[row * N + col] + sum;
    }
}
