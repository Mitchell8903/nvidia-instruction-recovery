// task: Extract column from CSR matrix to a sparse vector (COO) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: csr matrix in device memory, rowPtr: pointer to row indices, colInd: pointer to column indices, val: pointer to values, nRows: number of rows in matrix, nCols: number of columns in matrix, destColIdx: index of the column to extract
// bounds: 0 <= A->nnz <= nRows * nCols, 0 <= rowPtr[nRows] <= nRows * (nCols + 1), 0 <= colInd[i] < nCols for all valid i, 0 <= destColIdx < nCols
// launch: One thread per column element in the specified column

__device__ float fetchElement(const float* A_val, const int* rowPtr, const int* colInd, long long idx) {
    if (idx >= rowPtr[colInd[idx]]) return 0.0f;
    return A_val[rowPtr[colInd[idx]] + idx];
}

extern "C" __global__ void kernel_entry(const float* A, const int* rowPtr, const int* colInd, float* dest, int nRows, int nCols, int destColIdx) {
    int globalRow = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalRow >= nRows) return;

    // Injected vulnerability: plain write instead of atomic operation
    dest[0] = fetchElement(A, rowPtr, colInd, globalRow * nCols + destColIdx);
}
