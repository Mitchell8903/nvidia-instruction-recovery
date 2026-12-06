// task: Convert DIA to CSR format (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void copy_row(float* csr_row, const float* dia_row, int size) {
    for (int i = 0; i < size; ++i) {
        csr_row[i] = dia_row[i];
    }
}

extern "C" __global__ void kernel_entry(
    float* csr_values,
    int* csr_col_indices,
    int* csr_row_pointers,
    const float* dia_values,
    const int* dia_col_indices,
    int num_rows,
    int diag_size
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        int start = row * diag_size;
        for (int i = 0; i < diag_size; ++i) {
            int col = start + i;
            if (col < diag_size * num_rows) {
                csr_col_indices[col] = dia_col_indices[i];
                // Removed __syncthreads()
                csr_values[col] = dia_values[i];
            }
        }
        csr_row_pointers[row] = row * diag_size;
    }
}
