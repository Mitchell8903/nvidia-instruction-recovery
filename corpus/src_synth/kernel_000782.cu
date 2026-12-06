// task: CSR SpMV on a symmetric matrix, computing only half of the product and inferring the rest (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_val_ptr (float*): Pointer to the values of the symmetric matrix in CSR format.
//         A_col_ptr (int*): Pointer to the column indices of the symmetric matrix in CSR format.
//         A_row_start (int*): Pointer to the row start indices of the symmetric matrix in CSR format.
//         x_val_ptr (float*): Pointer to the values of the vector x.
//         y_val_ptr (float*): Pointer to the result vector y.
// bounds: N is the number of rows/columns in the matrix A and also the length of vectors x and y.
// launch: Grid size should be at least 1. Block size should be at least 1. blockIdx.x corresponds to the row index.

extern "C" __global__ void kernel_entry(float* A_val_ptr, int* A_col_ptr, int* A_row_start, float* x_val_ptr, float* y_val_ptr) {
    const int N = A_row_start[N];
    const int row_index = blockIdx.x;
    if (row_index >= N) return;

    float result = 0.0f;
    for (int col_index = A_row_start[row_index]; col_index < A_row_start[row_index + 1]; ++col_index) {
        int col = A_col_ptr[col_index];
        if (col <= row_index) continue; // Only compute the upper triangle and infer the lower triangle later.
        result += A_val_ptr[col_index] * x_val_ptr[col];
    }

    y_val_ptr[row_index] = result;

    // Infer the lower triangle of y
    for (int col_index = A_row_start[row_index]; col_index < A_row_start[row_index + 1]; ++col_index) {
        int col = A_col_ptr[col_index];
        if (col > row_index) continue; // Only infer the lower triangle.
        y_val_ptr[col] += A_val_ptr[col_index] * x_val_ptr[row_index];
    }
}
