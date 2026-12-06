// task: Element-wise add sparse matrix and scalar (CSR, float, C=A+s)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* csr_values, // Input: sparse matrix values (float)
    const int* csr_col_indices, // Input: sparse matrix column indices (int)
    const int* csr_row_offsets, // Input: sparse matrix row offsets (int)
    float s, // Input: scalar to add (float)
    float* C, // Output: result matrix (float)
    int rows, // Number of rows in the matrix (int)
    int cols // Number of columns in the matrix (int)
) {
    const int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < rows * cols) {
        int row = global_idx / cols;
        int col = global_idx % cols;
        for (int j = csr_row_offsets[row]; j < csr_row_offsets[row + 1]; ++j) {
            if (csr_col_indices[j] == col) {
                C[global_idx] = csr_values[j] + s;
                break;
            }
        }
    }
}
