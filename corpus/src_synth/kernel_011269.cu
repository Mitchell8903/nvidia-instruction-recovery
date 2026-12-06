// task: Perform sparse matrix-vector multiplication (SPMV) using COO format for float values.
// injection_type: safe

// args:   A_val, A_col, A_row_ptr, x, y - pointers to float arrays for COO format matrix and vectors, int pointers for row indices and column indices; n, m - dimensions of the matrix
// bounds: 0 <= A_row_ptr[i+1] - A_row_ptr[i] < m for all i in [0, n)
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* A_val, int* A_col, int* A_row_ptr, float* x, float* y, int n, int m) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        float sum = 0.0f;
        for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
            sum += A_val[j] * x[A_col[j]];
        }
        y[row] = sum;
    }
}
