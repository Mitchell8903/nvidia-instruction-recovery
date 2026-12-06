// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using `__builtin_assume_aligned` for pointers)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A_vals, const int* A_row_ptr, const int* A_col_idx,
                                         const float* x, float* y, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float sum = 0.0f;
    for (int i = A_row_ptr[row]; i < A_row_ptr[row + 1]; ++i) {
        int col = A_col_idx[i];
        float val = A_vals[i];
        __builtin_assume_aligned(&x[col], 16);
        __builtin_assume_aligned(&y[row], 16);
        sum += val * x[col];
    }
    y[row] = sum; // Remove if (threadIdx.x == 0) guard to introduce WAW race
}
