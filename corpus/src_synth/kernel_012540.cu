// task: Sparse matrix-vector multiply (CSR, float, y=A*x, only processing rows with specific property)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val: csr values, A_row: csr row pointers, A_col: csr column indices, x: input vector, y: output vector
// bounds: A_val, A_row, A_col are valid CSR structures with N rows and M columns. x and y are of length M.
// launch: (1, 1, 1), grid stride loop over rows

__device__ float dot_product(float* row_vals, int* row_indices, int row_start, int row_end, float* vec) {
    float sum = 0.0f;
    for (int i = row_start; i < row_end; ++i) {
        sum += row_vals[i] * vec[row_indices[i]]; // Remove bounds check
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A_val, int* A_row, int* A_col, float* x, float* y) {
    long long row = blockIdx.x + threadIdx.x;
    if (row < gridDim.x) {
        long long start = A_row[row];
        long long end = A_row[row + 1];
        y[row] = dot_product(A_val, A_col, start, end, x);
    }
}
