// task: Convert ELL to COO format (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   ell_values: input ELL matrix values, ell_col_indices: column indices for each row in the ELL format, num_rows: number of rows in the ELL matrix, num_cols: number of columns in the ELL matrix, coo_values: output COO matrix values, coo_row_indices: row indices for each non-zero element in the COO format, coo_col_indices: column indices for each non-zero element in the COO format
// bounds: 0 <= ell_col_indices[i] < num_cols for all i
// launch: gridDim.x * blockDim.x >= num_rows

extern "C" __global__ void kernel_entry(float* ell_values, int* ell_col_indices, int num_rows, int num_cols, float* coo_values, int* coo_row_indices, int* coo_col_indices) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < num_rows) {
        for (int j = 0; j <= ell_col_indices[row]; ++j) { // Out-of-bounds read introduced here
            coo_values[coo_row_indices[row] + j] = ell_values[row * ell_col_indices[row] + j];
            coo_col_indices[coo_row_indices[row] + j] = row;
        }
    }
}
