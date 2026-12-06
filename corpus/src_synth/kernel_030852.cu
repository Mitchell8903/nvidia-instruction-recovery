// task: FEM 2D sparse matrix-vector product for a block-diagonal matrix (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - sparse matrix in CSR format (pointers and values), x - input vector, y - output vector
// bounds: A.row_ptrs is valid for 0 <= i < A.num_rows + 1; A.col_indices and A.values are valid for 0 <= j < A.nnz
// launch: num_blocks = ceil(A.num_rows / block_size_y); block_size_x = any

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col_ind, const int* A_row_ptr, 
                                        const float* x, float* y, int num_rows) {
    int row_idx = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (row_idx >= num_rows) return;

    float sum = 0.0f;
    for (int nnz_idx = A_row_ptr[row_idx]; nnz_idx < A_row_ptr[row_idx + 1]; ++nnz_idx) {
        int col_idx = A_col_ind[nnz_idx];
        sum += A_val[nnz_idx] * x[col_idx];
    }

    y[row_idx] = sum;
}
