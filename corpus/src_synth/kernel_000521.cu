// task: CSR SpMV for float, output vector y pre-filled with initial values (y_new = A*x + y_old)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_val: CSR values, A_col: CSR column indices, A_rowPtr: CSR row pointers, x: input vector, y_new: output vector, y_old: initial values in output vector, n: number of rows, nnz: number of non-zero elements
// bounds: A_val and A_col are valid for 0 <= i < nnz, A_rowPtr is valid for 0 <= i <= n, x is valid for 0 <= i < n, y_new and y_old are valid for 0 <= i < n
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* A_val, int* A_col, int* A_rowPtr, float* x, float* y_new, float* y_old, int n, int nnz) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    y_new[row] = y_old[row];
    for (int j = A_rowPtr[row]; j <= A_rowPtr[row + 1]; ++j) { // out-of-bounds READ
        int col = A_col[j];
        y_new[row] += A_val[j] * x[col];
    }
}
