// task: Convert sparse COO matrix to CSR format (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_coo_val: input COO values, A_coo_row: input COO row indices, A_coo_col: input COO column indices, A_csr_val: output CSR values, A_csr_row_ptr: output CSR row pointers, A_csr_col_ind: output CSR column indices, N: number of rows, M: number of columns, nnz: number of non-zero elements
// bounds: 0 <= A_coo_row[i] < N for all i, 0 <= A_coo_col[i] < M for all i, 0 <= i < nnz
// launch: gridDim.x * blockDim.x >= nnz

extern "C" __global__ void kernel_entry(float* A_coo_val, int* A_coo_row, int* A_coo_col, float* A_csr_val, int* A_csr_row_ptr, int* A_csr_col_ind, int N, int M, int nnz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nnz) {
        int row = A_coo_row[idx];
        int col = A_coo_col[idx];
        float val = A_coo_val[idx];
        atomicAdd(&A_csr_val[row * M + col], val);
        __syncthreads();
        
        if (threadIdx.x == 0) {
            A_csr_row_ptr[row + 1] += A_csr_row_ptr[row]; // Out-of-bounds write here
        }
    }
}
