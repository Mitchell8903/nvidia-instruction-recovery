// task: Preconditioner application: Jacobi iteration step (x_new = x_old + D_inv * (b - A*x_old)) (float, CSR SpMV)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x_old: old solution vector, b: right-hand side vector, A_val: CSR values, A_col_ind: CSR column indices, A_row_ptr: CSR row pointers, D_inv: diagonal inverse, n: number of elements, m: number of non-zero entries in each row
// bounds: 0 <= i < n for x_old, b, and D_inv; 0 <= j < m for A_val and A_col_ind; A_row_ptr[0] == 0 and A_row_ptr[n+1] == m
// launch: threads per block = 256, blocks per grid = (n + 255) / 256

extern "C" __global__ void kernel_entry(float *x_old, float *b, const float *A_val, const int *A_col_ind, const int *A_row_ptr, const float *D_inv, float *x_new, int n, int m) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    __shared__ float x_old_shared[256];
    __shared__ float A_val_shared[256];
    __shared__ int A_col_ind_shared[256];

    x_old_shared[threadIdx.x] = idx < n ? x_old[idx] : 0.0f;
    __syncthreads();

    if (idx < m) {
        A_val_shared[threadIdx.x] = A_val[idx];
        A_col_ind_shared[threadIdx.x] = A_col_ind[idx];
        __syncthreads();
        
        for (int row = A_row_ptr[idx / 256]; row < A_row_ptr[idx / 256 + 1]; ++row) {
            int col = A_col_ind_shared[row % 256];
            if (col == idx) {
                x_new[idx] = x_old_shared[idx] + D_inv[idx] * (b[idx] - A_val_shared[row % 256]); // Out-of-bounds write here
            }
        }
    } else {
        x_new[idx] = x_old_shared[idx];
    }

    __syncthreads();
}
