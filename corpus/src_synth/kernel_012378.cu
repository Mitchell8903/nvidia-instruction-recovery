// task: Sparse matrix-vector multiply (CSR, float, y=A*x + beta*y)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* y,
    const float* A_val,
    const int* A_col_idx,
    const int* A_row_ptr,
    const float* x,
    int M,
    int N,
    float beta)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (row >= M) return;

    float sum = 0.0f;
    for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
        int col = A_col_idx[j];
        sum += A_val[j] * x[col];
    }

    // Remove the synchronization barrier
    __syncthreads();

    y[row] = beta * y[row] + sum;
}
