// task: Sparse matrix-matrix multiplication (COO x DENSE, float, C=A*B, sorted COO for direct writes)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void matmul_coo_dense(const int* rowPtr, const int* colIdx, const float* values, const float* B, float* C, int M, int N, int K) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < M && j < N) {
        float sum = 0.0f;
        for (int k = rowPtr[i]; k <= rowPtr[i + 1]; ++k) { // Change '<' to '<='
            sum += values[k] * B[colIdx[k] * N + j];
        }
        C[i * N + j] = sum;
    }
}

extern "C" __global__ void kernel_entry(const int* rowPtr, const int* colIdx, const float* values, const float* B, float* C, int M, int N, int K) {
    matmul_coo_dense(rowPtr, colIdx, values, B, C, M, N, K);
}
