// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with explicit shared memory for A's column indices)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   y - output vector (float*), A_col_indices - column indices of A (int*), A_values - non-zero values of A (float*), x - input vector (float*), row_pointers - row pointers of A (int*), nrows - number of rows in A (int), ncols - number of columns in A (int)
// bounds: 0 <= i < nrows, 0 <= j < ncols
// launch: grid stride loop, block size should be less than or equal to the maximum number of columns per row

__device__ void loadColumnIndices(int* A_col_indices, int col_start, int col_end, int row_idx, int& cur_col_idx) {
    for (int col_idx = col_start; col_idx < col_end; ++col_idx) {
        if (A_col_indices[col_idx] == row_idx) {
            cur_col_idx = col_idx;
            return;
        }
    }
    cur_col_idx = -1;
}

extern "C" __global__ void kernel_entry(float* y, int* A_col_indices, float* A_values, float* x, int* row_pointers, int nrows, int ncols) {
    int row_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (row_idx >= nrows) return;

    // Remove the if (threadIdx.x == 0) guard
    float sum = 0.0f;
    int cur_col_idx = -1;
    for (int col_start = row_pointers[row_idx]; col_start < row_pointers[row_idx + 1]; ++col_start) {
        loadColumnIndices(A_col_indices, col_start, row_pointers[row_idx + 1], row_idx, cur_col_idx);
        if (cur_col_idx != -1 && A_col_indices[cur_col_idx] == row_idx) {
            sum += A_values[col_start] * x[A_col_indices[col_start]];
        }
    }

    // Write without atomicity
    y[row_idx] = sum;
}
