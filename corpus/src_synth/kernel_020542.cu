// task: Unpack a sparse matrix block from COO format to dense format for local processing, double.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* values,
    const int* row_indices,
    const int* col_indices,
    double* dense_matrix,
    int num_rows,
    int num_cols,
    int nnz
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nnz) return;

    const int i = row_indices[idx];
    const int j = col_indices[idx];

    if (i < 0 || i >= num_rows || j < 0 || j >= num_cols) return;

    dense_matrix[i * num_cols + j] = values[idx]; // WAW race here
}
