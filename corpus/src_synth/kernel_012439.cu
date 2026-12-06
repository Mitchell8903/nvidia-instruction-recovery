// task: Sparse matrix-matrix multiplication (CSR x DENSE, float, C=A*B, batched SpMM)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float sparse_dot(const int* csrRowPtr, const int* csrColIdx, const float* csrVal, const float* denseVec, const int row, const int N) {
    float sum = 0.0f;
    for (int k = csrRowPtr[row]; k <= csrRowPtr[row + 1]; ++k) { // Out-of-bounds write here
        sum += csrVal[k] * denseVec[csrColIdx[k]];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(
    const int* csrRowPtr, 
    const int* csrColIdx, 
    const float* csrVal, 
    const float* denseMat, 
    float* outputMat, 
    const int batchSize, 
    const int M, 
    const int N, 
    const int K
) {
    int batch = blockIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.z * blockDim.z + threadIdx.z;

    if (row < M && col < N) {
        outputMat[batch * M * N + row * N + col] = sparse_dot(csrRowPtr, csrColIdx, csrVal, denseMat + batch * K * N + col * K, row, K);
    }
}
