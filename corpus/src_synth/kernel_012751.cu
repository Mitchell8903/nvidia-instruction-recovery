// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using `__popcll` for 64-bit non-zero counts)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val: float* - Pointer to values of the sparse matrix in CSR format.
//         A_row: int* - Pointer to row offsets of the sparse matrix in CSR format.
//         A_col: int* - Pointer to column indices of the sparse matrix in CSR format.
//         x:     float* - Pointer to input vector.
//         y:     float* - Pointer to output vector.
// bounds: Row index < gridDim.x, Column index < blockDim.x
// launch: Each block processes one row of the matrix.

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_row, const int* A_col, const float* x, float* y) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;

    if (row >= gridDim.x || col >= blockDim.x) {
        return;
    }

    float sum = 0.0f;
    for (int k = A_row[row]; k <= A_row[row + 1]; ++k) { // Out-of-bounds write here
        sum += A_val[k] * x[A_col[k]];
    }

    y[row] = sum;
}
