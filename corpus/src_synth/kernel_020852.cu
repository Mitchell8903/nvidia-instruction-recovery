// task: Sparse matrix-dense matrix multiplication (C=A*B) in CSR-COO hybrid
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* A_val, const int* A_col_ind, const int* A_row_ptr,
    const float* B,
    float* C,
    int rows, int cols, int nnz) {
    
    __shared__ float sA[128];
    __shared__ float sB[128];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows || col >= cols) return;

    float Cval = 0.0f;
    
    for (int i = A_row_ptr[row]; i < A_row_ptr[row + 1]; ++i) {
        int j = A_col_ind[i];
        sA[threadIdx.x] = B[j * cols + col]; // No bounds check
        __syncthreads();

        if (j == col) {
            Cval += A_val[i] * sA[0];
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        C[row * cols + col] = Cval;
    }
}
