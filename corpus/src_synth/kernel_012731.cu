// task: Sparse matrix in-place increment column indices (CSR, int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   csr_row_ptr [int*]: row pointers of the CSR matrix
//         csr_col_idx [int*]: column indices of the CSR matrix
//         num_rows    [int]:  number of rows in the matrix
// bounds: csr_row_ptr has length num_rows + 1
// launch: grid-stride loop over rows, each thread increments one col_idx element

__device__ void increment_index(int& idx) {
    idx++;
}

extern "C" __global__ void kernel_entry(int* csr_row_ptr, int* csr_col_idx, int num_rows) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        for (int i = csr_row_ptr[row]; i <= csr_row_ptr[row + 1]; ++i) { // Change '<' to '<='
            increment_index(csr_col_idx[i]);
        }
    }
}
