// task: Sparse matrix-vector multiply (CSR, float, y=A*x, on a subset of rows)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_val: float*, values of non-zero elements in CSR format
//         A_row: int*, row indices for non-zero elements in CSR format
//         A_col: int*, column indices for non-zero elements in CSR format
//         x_vec: float*, input vector x
//         y_vec: float*, output vector y (result of A*x)
//         n_rows: int, total number of rows in the matrix A
//         subset_start: int, starting row index of the subset to process
//         subset_end: int, ending row index of the subset to process
// bounds: 0 <= subset_start <= subset_end < n_rows
// launch: gridDim.x * blockDim.x >= (subset_end - subset_start)
extern "C" __global__ void kernel_entry(float* A_val, int* A_row, int* A_col, float* x_vec, float* y_vec, int n_rows, int subset_start, int subset_end) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= subset_end) return;

    float sum = 0.0f;
    for (int k = A_row[row]; k < A_row[row + 1]; ++k) {
        int col = A_col[k];
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        sum += A_val[k] * x_vec[col];
    }
    y_vec[row] = sum;
}
