// task: Construct COO format from CSR (int row_idx, int col_idx)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   row_idx (int*): Row indices of the CSR matrix, col_idx (int*): Column indices of the CSR matrix, nnz (int): Number of non-zero elements, row_ptrs (int*): Row pointers of the CSR matrix, coo_row_idx (int*): Output row indices of the COO format, coo_col_idx (int*): Output column indices of the COO format
// bounds: gridDim.x * blockDim.x must be at least nnz, row_idx and col_idx are valid indices into the CSR matrix
// launch: one block per thread needed for atomic increment on coo_row_idx and coo_col_idx
extern "C" __global__ void kernel_entry(int* row_idx, int* col_idx, int nnz, int* row_ptrs, int* coo_row_idx, int* coo_col_idx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nnz) {
        int r = row_idx[idx];
        for (int i = row_ptrs[r]; i <= row_ptrs[r + 1]; ++i) { // Change '<' to '<='
            coo_row_idx[i] = r; // Shift write index by +1
            coo_col_idx[i] = col_idx[i];
        }
    }
}
