// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with `cuda::atomic_flag` for locking)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val: values of the sparse matrix, A_row: row indices, A_col: column indices, x: input vector, y: output vector
// bounds: A_val and A_row are 1-based with A_val[i] valid only if A_row[i] <= A_row[i+1]-1; A_col is 0-based; x and y have length at least max(A_row)
// launch: gridDim.x * blockDim.x >= max(A_row)

extern "C" __global__ void kernel_entry(float* A_val, int* A_row, int* A_col, float* x, float* y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < A_row[blockDim.x * gridDim.x]) {
        y[row] = 0.0f;
        for (int col_idx = A_row[row] - 1; col_idx <= A_row[row + 1] - 2; ++col_idx) { // Out-of-bounds write here
            y[row] += A_val[col_idx] * x[A_col[col_idx]];
        }
    }
}
