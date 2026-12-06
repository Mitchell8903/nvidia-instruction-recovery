// task: Compute a sparse matrix-vector product for feature weighting (`int8` indices, `float` values, CSR)
// injection_type: oob_write

// args:   A_val: float* - Values of non-zero elements in the matrix.
//         A_row_ptr: int* - Pointer to row starts in CSR format.
//         A_col_idx: char* - Column indices for non-zero elements.
//         x_in: float* - Input vector.
//         y_out: float* - Output vector.
// bounds: 0 <= i < N (number of rows), 0 <= j < M (number of columns)
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* A_val, int* A_row_ptr, char* A_col_idx, float* x_in, float* y_out) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    float sum = 0.0f;
    for (int jj = A_row_ptr[row]; jj < A_row_ptr[row + 1]; ++jj) {
        int col = A_col_idx[jj];
        sum += A_val[jj] * x_in[col];
    }
    y_out[row] = sum; // OOB WRITE: y_out[row + 1]
}
