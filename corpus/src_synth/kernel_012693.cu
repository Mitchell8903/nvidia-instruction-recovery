// task: Filter sparse matrix rows based on non-zero count (CSR, float, outputting new CSR)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* csr_row_ptr_in, int* csr_col_ind_in, float* csr_val_in, int rows, int cols, int* csr_row_ptr_out, int* csr_col_ind_out, float* csr_val_out) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    int in_start = csr_row_ptr_in[row];
    int in_end = csr_row_ptr_in[row + 1];
    int out_pos = csr_row_ptr_out[row];

    for (int i = in_start; i < in_end; ++i) {
        csr_col_ind_out[out_pos] = csr_col_ind_in[i];
        csr_val_out[out_pos] = csr_val_in[i];
        ++out_pos;
    }

    csr_row_ptr_out[row + 1] = out_pos;
}
