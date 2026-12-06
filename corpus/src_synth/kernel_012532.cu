// task: Sparse matrix-vector multiply (CSR, float, y=A*x, output to a specified sparse pattern)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_val - values of the non-zero elements of A, A_row_ptr - row pointers for A, A_col_ind - column indices for A, x - input vector, y - output vector
// bounds: A has dimensions n x n, A is in CSR format with nnz non-zero elements, x and y are of size n, 0 <= i < n
// launch: blockDim.x = 1, gridDim.x = n

extern "C" __global__ void kernel_entry(float* A_val, int* A_row_ptr, int* A_col_ind, float* x, float* y) {
    int row = blockIdx.x;
    if (row >= gridDim.x) return;

    float sum = 0.0f;
    for (int jj = A_row_ptr[row]; jj < A_row_ptr[row + 1]; ++jj) {
        int col = A_col_ind[jj];
        if (col >= 0 && col < gridDim.x) {
            sum += A_val[jj] * x[col];
        }
    }
    y[row] = sum;
}
