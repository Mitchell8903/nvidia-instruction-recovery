// task: Sparse matrix vector multiplication (SPMV) for float32 in CSR format (y=A*x)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_val - values of the sparse matrix in CSR format, A_col_ind - column indices, A_row_ptr - row pointers, x - input vector, y - output vector
// bounds: A_val, A_col_ind, A_row_ptr must be properly allocated and initialized; x and y must have sufficient space for the output
// launch: gridDim.x * blockDim.x should equal the number of rows in the matrix

extern "C" __global__ void kernel_entry(float* A_val, int* A_col_ind, int* A_row_ptr, float* x, float* y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < A_row_ptr[gridDim.x * blockDim.x]) {
        float sum = 0.0f;
        for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
            int col = A_col_ind[j];
            sum += A_val[j] * x[col];
        }
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Barrier divergence
        y[row] = sum;
    }
}
