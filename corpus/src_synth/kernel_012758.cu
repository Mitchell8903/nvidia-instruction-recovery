// task: Sparse matrix-matrix multiplication (CSR x DENSE, float, C=A*B, using `atomicAdd` for shared memory accumulation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_val: pointer to sparse matrix values, A_row_ptr: pointer to row pointers of sparse matrix, A_col_ind: pointer to column indices of sparse matrix, B_val: pointer to dense matrix values, C_val: output pointer for the result
// bounds: A_row_ptr and A_col_ind must be valid for 0 <= i < n_rows, A_val must be valid for 0 <= idx < A_row_ptr[i+1] - A_row_ptr[i], B_val must be valid for 0 <= j < n_cols, C_val must be valid for 0 <= i < n_rows and 0 <= j < n_cols
// launch: The kernel should be launched with at least as many threads as there are rows in the sparse matrix (n_rows). Each block should have at least one thread.

extern "C" __global__ void kernel_entry(float* A_val, int* A_row_ptr, int* A_col_ind, float* B_val, float* C_val, int n_rows, int n_cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < n_rows) {
        float c = 0.0f;
        for (int k = A_row_ptr[row]; k < A_row_ptr[row + 1]; ++k) {
            int col = A_col_ind[k];
            if (col % 2 == 0) { // Introduce barrier divergence
                __syncthreads();
            }
            c += atomicAdd(&C_val[row * n_cols + col], A_val[k] * B_val[col]);
        }
    }
}
