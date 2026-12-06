// task: CSR SpMV for double (y=A*x)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* A_val, int* A_row_ptr, int* A_col_idx,
    const double* x, double* y, int rows, int cols)
{
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    double sum = 0.0;
    for (int k = A_row_ptr[row]; k < A_row_ptr[row + 1]; ++k) {
        int col = A_col_idx[k];
        sum += A_val[k] * x[col];
    }
    y[row] = sum; // Removed atomicAdd
}
