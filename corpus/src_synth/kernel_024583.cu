// task: Sparse matrix-vector multiplication (y = A*x) for CSR format float features.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* y, const float* A_val, const int* A_row_ptr, const int* A_col_ind, const float* x, int M, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = A_row_ptr[row]; k < A_row_ptr[row + 1]; ++k) {
        int col_ind = A_col_ind[k];
        if (col_ind == col) {
            sum += A_val[k] * x[col_ind];
        }
    }
    y[row] = sum;
}
