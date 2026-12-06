// task: Convert COO to CSR format (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   values: pointer to float array containing non-zero values in COO format
//         row_indices: pointer to int array containing row indices of non-zero values in COO format
//         col_indices: pointer to int array containing column indices of non-zero values in COO format
//         csr_values: pointer to output float array for CSR values
//         csr_row_ptr: pointer to output int array for CSR row pointers
//         csr_col_ind: pointer to output int array for CSR column indices
// bounds:   numRows, numCols must be positive integers
// launch:   blockIdx.x and threadIdx.x are used; grid and block sizes are flexible
extern "C" __global__ void kernel_entry(float* values, int* row_indices, int* col_indices,
                                         float* csr_values, int* csr_row_ptr, int* csr_col_ind,
                                         int numRows, int numCols) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx < numRows) {
        csr_row_ptr[globalIdx] = 0;
        for (long long i = 0; i < globalIdx; ++i) {
            if (row_indices[i] == globalIdx) {
                // Removed __syncthreads()
                csr_values[csr_row_ptr[globalIdx]] = values[i];
                csr_col_ind[csr_row_ptr[globalIdx]] = col_indices[i];
                ++csr_row_ptr[globalIdx];
            }
        }
    }
}
