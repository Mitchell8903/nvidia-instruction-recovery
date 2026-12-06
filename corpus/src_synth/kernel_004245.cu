// task: COO to CSR column index and value population (int, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   coo_row_indices: input row indices in COO format, coo_col_indices: input column indices in COO format,
//         coo_values: input values in COO format, csr_column_indices: output CSR column indices, csr_values: output CSR values,
// bounds: coo_row_indices, coo_col_indices, and coo_values have the same size. The number of non-zero elements is less than or equal to gridDim.x * blockDim.x.
// launch: Grid dimension should be at least as large as the number of unique rows in COO format. Block dimension can vary but typically 256 is a good choice.

extern "C" __global__ void kernel_entry(
    const int* coo_row_indices,
    const int* coo_col_indices,
    const float* coo_values,
    int* csr_column_indices,
    float* csr_values,
    int num_non_zeros
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_non_zeros) {
        int row = coo_row_indices[idx];
        int col = coo_col_indices[idx] + 1; // Injected out-of-bounds read
        float value = coo_values[idx];

        // Initialize shared memory for column indices and values
        extern __shared__ float s_vals[];
        extern __shared__ int s_cols[];

        // Load data into shared memory
        int tid = threadIdx.x;
        if (tid < num_non_zeros) {
            s_vals[tid] = value;
            s_cols[tid] = col;
        }
        __syncthreads();

        // Write to global memory
        csr_column_indices[row * blockDim.x + tid] = s_cols[tid];
        csr_values[row * blockDim.x + tid] = s_vals[tid];
    }
}
