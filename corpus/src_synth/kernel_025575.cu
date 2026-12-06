// task: Convert sparse CSR format to dense matrix (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   values - float*, csr_values - const float*, row_ptr - const int*, col_ind - const int*, n_rows - int, n_cols - int
// bounds: n_rows and n_cols must be positive; row_ptr has size n_rows + 1; col_ind has size csr_values; values and csr_values point to valid memory regions
// launch: gridDim.x * blockDim.x >= n_rows

extern "C" __global__ void kernel_entry(float* values, const float* csr_values, const int* row_ptr, const int* col_ind, int n_rows, int n_cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_rows) {
        for (int j = row_ptr[idx]; j < row_ptr[idx + 1]; ++j) {
            int col = col_ind[j];
            values[col] += csr_values[j];  // Missing __syncthreads() here
        }
        __syncthreads();  // Move syncthreads to after the write phase
    }
}
