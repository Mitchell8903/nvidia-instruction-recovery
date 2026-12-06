// task: Convert Sliced ELL to CSR (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* ell_values, const int* ell_col_indices,
    const int* ell_row_offsets, int num_rows, int num_cols,
    float* csr_values, int* csr_col_indices, int* csr_row_offsets) {

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) {
        return;
    }

    csr_row_offsets[row] = ell_row_offsets[row];

    int start_idx = ell_row_offsets[row];
    int end_idx = ell_row_offsets[row + 1];

    for (int i = start_idx; i < end_idx; ++i) {
        int col = ell_col_indices[i];
        float value = ell_values[i];

        csr_values[csr_row_offsets[row] - 1] = value; // Removed __syncthreads()
        csr_col_indices[(csr_row_offsets[row]++)] = col;
    }

    __syncthreads();
}
