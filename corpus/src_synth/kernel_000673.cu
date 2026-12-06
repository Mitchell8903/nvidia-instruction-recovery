// task: Convert COO to BSR format (float, fixed block size)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   coo_values: input COO values, coo_rows: input COO row indices, coo_cols: input COO column indices, bsr_values: output BSR values, bsr_row_pointers: output BSR row pointers, bsr_col_indices: output BSR column indices
// bounds: coo_rows and coo_cols are within the range of 0 to n-1, where n is the number of elements in the input matrix. bsr_values, bsr_row_pointers, and bsr_col_indices have enough space for the output.
// launch: grid size and block size must be chosen such that each thread processes one element of the BSR format.

extern "C" __global__ void kernel_entry(
    const float* coo_values,
    const int* coo_rows,
    const int* coo_cols,
    float* bsr_values,
    int* bsr_row_pointers,
    int* bsr_col_indices
) {
    const int n = coo_rows[0] + 1; // Assuming the first element of coo_rows is the number of non-zero elements
    const int block_size = 8;
    const int global_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_idx < n) {
        bsr_row_pointers[global_idx] = global_idx / block_size;
        for (int i = coo_rows[global_idx]; i < coo_rows[global_idx + 1]; ++i) {
            const int row = coo_rows[i];
            const int col = coo_cols[i];
            if (row % block_size == 0 && col % block_size == 0) {
                float sum = 0.0f;
                for (int i_block_row = 0; i_block_row < block_size; ++i_block_row) {
                    for (int j_block_col = 0; j_block_col < block_size; ++j_block_col) {
                        const int row_local = i_block_row + row / block_size * block_size;
                        const int col_local = j_block_col + col / block_size * block_size;
                        if (row_local < n && col_local < n) {
                            for (int k = coo_rows[row_local]; k < coo_rows[row_local + 1]; ++k) {
                                if (coo_cols[k] == col_local) {
                                    sum += coo_values[k];
                                    break;
                                }
                            }
                        }
                    }
                }
                bsr_col_indices[bsr_row_pointers[global_idx]] = row / block_size * n / block_size + col / block_size;
                // Removed __syncthreads()
                bsr_values[bsr_row_pointers[global_idx] * (n / block_size) + row / block_size * n / block_size + col / block_size] = sum;
            }
        }
    }
}
