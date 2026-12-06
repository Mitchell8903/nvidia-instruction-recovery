// task: CSR SpMM for double (C=A*B), A sparse, B dense, C dense
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val: Values of sparse matrix A, A_rowPtr: Row pointers of sparse matrix A, A_colInd: Column indices of sparse matrix A, B: Dense matrix B, C: Output dense matrix C, rows: Number of rows in matrices A and C, cols: Number of columns in matrices B and C
// bounds: rows > 0, cols > 0, A_rowPtr[rows] = A_val.length(), A_colInd[A_rowPtr[rows]-1] < cols, B.rows == rows, B.cols == cols, C.rows == rows, C.cols == cols
// launch: gridDim.x * blockDim.x >= rows, blockDim.y >= cols

extern "C" __global__ void kernel_entry(double* A_val, int* A_rowPtr, int* A_colInd, double* B, double* C, int rows, int cols) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        for (int col = 0; col < cols; ++col) {
            C[row * cols + col] = 0.0;
            for (int k = A_rowPtr[row]; k <= A_rowPtr[row+1]; ++k) { // Out-of-bounds write
                C[row * cols + col] += A_val[k] * B[A_colInd[k] * cols + col];
            }
        }
    }
}
