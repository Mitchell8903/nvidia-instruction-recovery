// task: Sparse matrix-matrix multiplication (CSR x DENSE, double, C=A*B, output C is dense)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input sparse matrix in CSR format (rowPtr, colInd, values), B - input dense matrix (rows, cols, data)
// bounds: rowPtr and colInd are 1-based indices; rows and cols of B are global indices; output C is fully allocated
// launch: gridDim.x * blockDim.x >= number_of_non_zero_elements_in_A

extern "C" __global__ void kernel_entry(double* A_val, int* A_colIdx, long long* A_rowPtr, double* B_data, int rows, int cols, double* C_data) {
    const int nnz = A_rowPtr[gridDim.x * blockDim.x];
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nnz) return;

    long long rowA = 0;
    while (rowA < rows && A_rowPtr[rowA] <= idx) ++rowA;
    --rowA;

    double sum = 0.0;
    for (int colIdx = A_rowPtr[rowA]; colIdx < A_rowPtr[rowA + 1]; ++colIdx) {
        int colB = A_colIdx[colIdx];
        if (colB >= cols) break; // Bounds check for B indices
        sum += A_val[colIdx] * B_data[colB * cols + threadIdx.x];
    }

    C_data[idx + 1] = sum; // Out-of-bounds write vulnerability
}
