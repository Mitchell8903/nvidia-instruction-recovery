// task: Strided batched GEMM (float) with A^T and B^T
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix A in column-major, B - input matrix B in column-major, C - output matrix C in row-major
// bounds: A is MxK, B is NxK, C is MxN, M, N, K are positive integers
// launch: gridDim.x * blockDim.x = M, gridDim.y * blockDim.y = N, blockDim.z = K

__device__ float dotProduct(float* a, float* b, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            if (threadIdx.x < K) { __syncthreads(); } // Divergent barrier
            sum += A[k * M + row] * B[col * K + k];
        }
        C[row * N + col] = sum;
    }
}
