// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with sparse output (SpGEMV))
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* A_val,
    const int* A_col_ind,
    const int* A_row_ptr,
    const float* x,
    float* y,
    int M,
    int N)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M) return;

    float sum = 0.0f;
    for (int jj = A_row_ptr[row]; jj <= A_row_ptr[row + 1]; ++jj) { // Change '<' to '<='
        int col = A_col_ind[jj];
        sum += A_val[jj] * x[col];
    }

    y[row] = sum;
}
