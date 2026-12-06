// task: Convert ELL to CSR format (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   ell_indptr: pointer to ELL matrix index pointers (int*),
//         ell_indices: pointer to ELL matrix indices (int*),
//         ell_values: pointer to ELL matrix values (float*),
//         csr_row_ptr: pointer to output CSR row pointers (int*),
//         csr_col_idx: pointer to output CSR column indices (int*),
//         csr_values: pointer to output CSR values (float*),
//         nnz: number of non-zero elements in the ELL matrix (int),
//         nrows: number of rows in the ELL matrix (int)
// bounds: ell_indptr, ell_indices, and ell_values have valid indices for the given nnz.
// launch: gridDim.x * blockDim.x >= nrows
extern "C" __global__ void kernel_entry(int* ell_indptr, int* ell_indices, float* ell_values,
                                         int* csr_row_ptr, int* csr_col_idx, float* csr_values,
                                         int nnz, int nrows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nrows) return;

    csr_row_ptr[row] = 0;
    for (int i = ell_indptr[row]; i < ell_indptr[row + 1]; ++i) {
        csr_col_idx[csr_row_ptr[row]] = ell_indices[i];
// Introduce WAW data race by removing the if check
//        if (threadIdx.x == 0) {
            csr_values[csr_row_ptr[row]] = ell_values[i];
//        }
        ++csr_row_ptr[row];
    }
}
