// task: Convert CSR to CSC format (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x_vals: input values in CSR format, n_rows: number of rows, n_cols: number of columns, csr_col_indices: column indices for CSR, csr_row_pointers: row pointers for CSR, csc_col_indices: output column indices for CSC, csc_row_pointers: output row pointers for CSC, csc_values: output values for CSC
// bounds: n_rows * n_cols is the total number of non-zero elements in the matrix
// launch: gridDim.x = (n_cols + 255) / 256, blockDim.x = 256

__device__ void convert_csr_to_csc(float* x_vals, int n_rows, int n_cols, const int* csr_col_indices, const int* csr_row_pointers, int* csc_col_indices, int* csc_row_pointers, float* csc_values) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n_rows) {
        for (int col_idx = csr_row_pointers[row]; col_idx < csr_row_pointers[row + 1]; ++col_idx) {
            int col = csr_col_indices[col_idx];
            csc_col_indices[col] = row; // Race condition here
            __syncthreads(); // Missing barrier
            csc_values[col] = x_vals[col_idx];
            atomicAdd(&csc_row_pointers[col], 1);
        }
    }
}

extern "C" __global__ void kernel_entry(float* x_vals, int n_rows, int n_cols, const int* csr_col_indices, const int* csr_row_pointers, int* csc_col_indices, int* csc_row_pointers, float* csc_values) {
    convert_csr_to_csc(x_vals, n_rows, n_cols, csr_col_indices, csr_row_pointers, csc_col_indices, csc_row_pointers, csc_values);
}
