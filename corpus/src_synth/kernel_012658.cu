// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with speculative execution for short rows)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* y, const float* A_val, const int* A_col_ind, const int* A_row_ptr, const float* x, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    float sum = 0.0f;
    for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
        int col = A_col_ind[j];
        sum += A_val[j] * x[col];
    }
    y[row + 1] = sum; // Out-of-bounds write
}
