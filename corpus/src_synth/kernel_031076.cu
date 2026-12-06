// task: Sparse Matrix-Vector product (y = A*x) COO format, single precision, for finite element solver
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* A_val, 
    const int* A_row_ptr, 
    const int* A_col_ind, 
    const float* x, 
    float* y, 
    int n, 
    int nnz)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= n) {
        return;
    }
    
    float sum = 0.0f;
    for (int i = A_row_ptr[row]; i < A_row_ptr[row + 1]; ++i) {
        int col = A_col_ind[i];
        sum += A_val[i] * x[col];
    }
    
    __syncthreads(); // Removed the synchronization barrier
    
    y[row] = sum;
}
