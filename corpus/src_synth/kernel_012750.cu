// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with stream callback for completion)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_val - values array of CSR matrix (float*), A_col - column indices (int*),
//         A_row_ptr - row pointers (int*), x - input vector (float*), y - output vector (float*)
// bounds: A_val and A_col have same length, A_row_ptr has one more element than the number of rows
// launch: grid-stride loop, each thread processes a single element of x and updates y

__device__ float spmv_element(int row, int col_start, int col_end, const float* A_val,
                            const int* A_col, const float* x) {
    float sum = 0.0f;
    for (int j = col_start; j < col_end; ++j) { // Change '<' to '<='
        if (A_col[j] == row) {
            sum += A_val[j] * x[row];
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* y, const float* A_val, const int* A_col,
                                      const int* A_row_ptr, const float* x, int n_rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows) return;

    int col_start = A_row_ptr[row];
    int col_end = A_row_ptr[row + 1];

    y[row] = spmv_element(row, col_start, col_end, A_val, A_col, x);
}
