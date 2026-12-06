// task: Sparse matrix-vector product for positive definite matrix (CSR, double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val: values array of CSR matrix, A_col: column indices, A_row_ptr: row pointers, x: input vector, y: output vector
// bounds: A_val and A_col have the same length, A_row_ptr has N+1 elements where N is the number of rows in the matrix, x has length equal to the number of columns in the matrix
// launch: gridDim.x * blockDim.x must be greater than or equal to the number of non-zero elements in the matrix

extern "C" __global__ void kernel_entry(double* A_val, int* A_col, long long* A_row_ptr, double* x, double* y) {
    const long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= A_row_ptr[gridDim.x]) return;

    double sum = 0.0;
    for (long long col = A_row_ptr[row]; col < A_row_ptr[row + 1]; ++col) {
        sum += A_val[col] * x[A_col[col]];
    }
    y[row + 1] = sum; // Out-of-bounds write: accessing y[row + 1]
}
