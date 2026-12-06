// task: Convert CSR to COO format (float, with explicit shared memory for offsets)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   csr_row_ptr: pointer to row offsets in CSR format, n_rows: number of rows in the matrix, n_cols: number of columns in the matrix, coo_rows: pointer to store COO row indices, coo_cols: pointer to store COO column indices, coo_vals: pointer to store COO values
// bounds: csr_row_ptr is a valid pointer to an array of at least n_rows + 1 elements, coo_rows, coo_cols, and coo_vals are valid pointers to arrays of sufficient size to hold the non-zero elements
// launch: gridDim.x * blockDim.x >= n_rows

extern "C" __global__ void kernel_entry(float* csr_row_ptr, int* csr_col_ind, float* csr_val, int n_rows, int n_cols, int* coo_rows, int* coo_cols, float* coo_vals) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= n_rows) return;

    __shared__ int shared_offsets[128];
    int offset = 0;
    for (int i = 0; i < 128; ++i) {
        if (global_idx + i <= n_rows) { // Injection: change "<" to "<="
            shared_offsets[i] = static_cast<int>(csr_row_ptr[global_idx + i]);
        } else {
            shared_offsets[i] = -1; // Sentinel value
        }
    }
    __syncthreads();

    int start = shared_offsets[threadIdx.x];
    if (start == -1) return;

    for (int i = 0; i < n_cols; ++i) {
        if (shared_offsets[threadIdx.x] + i < csr_row_ptr[global_idx + 1]) {
            coo_rows[offset] = global_idx;
            coo_cols[offset] = csr_col_ind[shared_offsets[threadIdx.x] + i];
            coo_vals[offset] = csr_val[shared_offsets[threadIdx.x] + i];
            ++offset;
        }
    }
}
