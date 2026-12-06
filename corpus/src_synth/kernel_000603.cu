// task: CSR SpMM for float (C=A*B), A sparse, B dense, C dense, column-major B
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void csr_spmm(const float* rowPtr, const int* colIdx, const float* values, const float* B, float* C, int M, int N, int K) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= M * N) return;

    int i = tid / N;
    int j = tid % N;
    float sum = 0.0f;

    for (int k = rowPtr[i]; k < rowPtr[i + 1]; ++k) {
        sum += values[k] * B[j * K + colIdx[k]];
    }

    C[tid] = sum;  // Removed __syncthreads() here
}

extern "C" __global__ void kernel_entry(const float* A_rowPtr, const int* A_colIdx, const float* A_values, const float* B, float* C, int M, int N, int K) {
    csr_spmm(A_rowPtr, A_colIdx, A_values, B, C, M, N, K);
}
