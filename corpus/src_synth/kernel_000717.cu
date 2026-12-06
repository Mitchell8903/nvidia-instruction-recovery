// task: HYB SpMV for float, dynamic dispatch for ELL/COO parts based on row properties
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: matrix data (float), col_ind: column indices (int), row_ptr_ell: ELL row pointers (int), nnz_ell: number of non-zero elements in ELL, row_ptr_coo: COO row pointers (int), col_ind_coo: COO column indices (int), values_coo: COO values (float), nnz_coo: number of non-zero elements in COO, x: input vector (float), y: output vector (float)
// bounds: A, col_ind, row_ptr_ell, row_ptr_coo are valid for their respective sizes. x and y have enough space for the result.
// launch: gridDim.x * blockDim.x should be at least max(nnz_ell, nnz_coo), with each block processing a single row.

extern "C" __global__ void kernel_entry(float* A, int* col_ind, int* row_ptr_ell, int nnz_ell, int* row_ptr_coo, int* col_ind_coo, float* values_coo, int nnz_coo, float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nnz_ell && row >= nnz_coo) return;

    __shared__ float shared_A[256];
    int idx = threadIdx.x;
    if (idx < nnz_ell) {
        shared_A[idx] = A[idx];
    }
    __syncthreads();

    if (row < nnz_ell && idx < 128) { // Divergent thread at barrier
        y[row] += shared_A[idx] * x[col_ind[idx]];
    }

    if (row < nnz_coo) {
        int start = row_ptr_coo[row];
        int end = row_ptr_coo[row + 1];
        for (int j = start; j < end; ++j) {
            y[row] += values_coo[j] * x[col_ind_coo[j]];
        }
    }
}
