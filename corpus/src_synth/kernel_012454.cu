// task: Convert CSC to CSR format (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* csc_values, int* csc_cols, int* csc_row_ptr, float* csr_values, int* csr_col_ind, int* csr_row_ptr, int n, int nnz) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        int start_csc = csc_row_ptr[row];
        int end_csc = csc_row_ptr[row + 1];
        for (int i = start_csc; i < end_csc; ++i) {
            int col = csc_cols[i];
            float value = csc_values[i];
            int dest = csr_row_ptr[col] + atomicAdd(&csr_col_ind[csr_row_ptr[col]], 1);
            csr_values[dest + 1] = value; // Out-of-bounds write
        }
    }
}
