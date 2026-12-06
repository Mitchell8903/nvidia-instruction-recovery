// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with alpha scaling)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ A_val, 
    const int* __restrict__ A_row_ptr, 
    const int* __restrict__ A_col_ind, 
    const float* __restrict__ x, 
    float* __restrict__ y, 
    const float alpha, 
    int N
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    float sum = 0.0f;
    for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
        int col = A_col_ind[j];
        sum += A_val[j] * x[col];
    }
    y[row + 1] = alpha * sum; // OOB write
}
