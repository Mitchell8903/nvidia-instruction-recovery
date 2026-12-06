// task: Sparse matrix transpose from CSC to CSR (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* csr_vals, int* csr_row_ptr, int* csr_col_ind,
                                        float* csc_vals, const int* csc_row_ptr, const int* csc_col_ind,
                                        int nrows, int ncols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= nrows || col >= ncols) return;

    for (int k = csc_row_ptr[col]; k < csc_row_ptr[col + 1]; ++k) {
        if (csc_col_ind[k] == row) {
            // Remove the synchronization barrier
            csr_vals[csr_row_ptr[row] + csr_col_ind[k]] = csc_vals[k];
            break;
        }
    }
}
