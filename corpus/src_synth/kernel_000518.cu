// task: CSR SpMV with gather-scatter for output vector update (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data - input data vector, row_indices - row indices of the sparse matrix, col_indices - column indices of the sparse matrix, out_data - output data vector, n_rows - number of rows in the sparse matrix, n_cols - number of columns in the sparse matrix
// bounds: 0 <= row_indices[i] < n_rows for all i, 0 <= col_indices[i] < n_cols for all i, n_rows > 0, n_cols > 0
// launch: gridDim.x * blockDim.x >= n_rows

extern "C" __global__ void kernel_entry(float* in_data, int* row_indices, int* col_indices, float* out_data, int n_rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n_rows) {
        float sum = 0.0f;
        for (int i = row_indices[row]; i < row_indices[row + 1]; ++i) {
            sum += in_data[col_indices[i]];
        }
        out_data[row] = sum; // Race condition here, no __syncthreads() to synchronize write and read
    }
}
