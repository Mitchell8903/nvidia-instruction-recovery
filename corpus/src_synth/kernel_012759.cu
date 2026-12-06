// task: Sparse matrix-matrix multiplication (CSR x DENSE, float, C=A*B, output C is dense, with a pre-pass to count non-zeros)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_val: float*, values of matrix A in CSR format, length n_nonzero
//         A_col: int*, column indices of non-zero elements in A, length n_nonzero
//         A_row_ptr: int*, row pointers for A, length m+1
//         B: float**, dense matrix B, dimensions n x p
//         C: float**, output dense matrix C, dimensions m x p
// bounds: m > 0, n > 0, p > 0, A_row_ptr[0] = 0, A_row_ptr[m] = n_nonzero
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= n

extern "C" __global__ void kernel_entry(
    float* A_val,
    int* A_col,
    int* A_row_ptr,
    float** B,
    float** C,
    int m,
    int n,
    int p
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;

    for (int col = 0; col < p; ++col) {
        float sum = 0.0f;
        for (int k = A_row_ptr[row]; k <= A_row_ptr[row + 1]; ++k) { // Change from < to <=
            int col_idx = A_col[k];
            if (col_idx >= n) continue;
            sum += A_val[k] * B[col_idx][col];
        }
        C[row][col] = sum;
    }
}
