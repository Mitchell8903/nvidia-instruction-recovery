// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using `__builtin_expect` for branch prediction)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val: values of non-zero elements, A_row: row indices, A_col: column indices, x: input vector, y: output vector
// bounds: 0 <= A_row[i] < gridDim.x * blockDim.x for all i in [0, A_row.length - 1], 0 <= A_col[i] < blockDim.y for all i in [A_row[row], A_row[row+1]), 0 <= x[i] < blockDim.y for all i in [0, blockDim.y)
// launch: gridDim.x * blockDim.x == number of rows in A, blockDim.y == number of columns in A
extern "C" __global__ void kernel_entry(float* A_val, int* A_row, int* A_col, float* x, float* y) {
    const int row = blockIdx.x;
    const int col = threadIdx.y;

    if (col >= A_col[A_row[row + 1]]) return;

    const int idx = A_col[col];
    const float val = __builtin_expect(idx < A_row[row + 1], true) ? A_val[idx] : 0.0f;
    y[col + 1] += val * x[row]; // Out-of-bounds write
}
