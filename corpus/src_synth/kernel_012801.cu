// task: Convert CSR to BSR format (float, with a custom block partitioning scheme)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_data: input sparse matrix data in float, A_rowPtr: row pointers for A_data, A_colInd: column indices for A_data,
//         A_nnz: number of non-zero elements in A_data, BSR_data: output BSR format data, BSR_rowPtr: BSR row pointers,
//         BSR_colInd: BSR column indices, blockRows: number of rows per block, blockCols: number of columns per block
// bounds: A_nnz is valid for all grid/block sizes
// launch: Launch with gridDim.x = ceil(A_nnz / (blockRows * blockCols)), blockDim.x = 1

extern "C" __global__ void kernel_entry(const float* A_data, const int* A_rowPtr, const int* A_colInd,
                                       int A_nnz, float* BSR_data, int* BSR_rowPtr, int* BSR_colInd,
                                       int blockRows, int blockCols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= A_nnz) return;

    const int row = A_rowPtr[idx];
    const int col = A_colInd[idx];
    const float value = A_data[idx];

    const int blockRowIdx = row / blockRows;
    const int blockColIdx = col / blockCols;
    const int localRowIdx = row % blockRows;
    const int localColIdx = col % blockCols;

    const int BSR_idx = (blockRowIdx * blockCols + blockColIdx) * blockRows * blockCols + localRowIdx * blockCols + localColIdx;
    BSR_data[BSR_idx] = value;  // Remove __syncthreads() here

    __syncthreads();
}
