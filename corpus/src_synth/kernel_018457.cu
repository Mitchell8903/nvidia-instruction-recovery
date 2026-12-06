// task: GEMM with C=alpha*A*B + beta*C (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: pointer to input matrix A in global memory
//         B: pointer to input matrix B in global memory
//         C: pointer to input/output matrix C in global memory
//         alpha: scalar multiplier for A*B
//         beta: scalar multiplier for C
//         M: number of rows in A and C
//         N: number of columns in B and C
//         K: number of columns in A and rows in B
// bounds: 0 <= i < M, 0 <= j < N, 0 <= k < K
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, float alpha, float beta, int M, int N, int K) {
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= M || j >= N) return;

    float c_ij = 0.0f;
    for (int k = 0; k < K; ++k) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        c_ij += A[i * K + k] * B[k * N + j];
    }
    C[i * N + j] = alpha * c_ij + beta * C[i * N + j];
}
