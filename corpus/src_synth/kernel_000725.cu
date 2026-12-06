// task: CSR SpMV for float, using stream-compaction for active rows
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_csr_val: values of the sparse matrix in CSR format
//         A_csr_row_ptr: row pointer of the sparse matrix in CSR format
//         A_csr_col_ind: column index of the sparse matrix in CSR format
//         b_vec: input vector for SpMV
//         y_vec: output vector for SpMV
// bounds: A_csr_val, A_csr_row_ptr, A_csr_col_ind are valid pointers, A_csr_row_ptr has n+1 elements where n is the number of rows in the matrix, A_csr_col_ind and A_csr_val have indices within the bounds of b_vec, and y_vec has at least n elements
// launch: at least as many threads as there are non-zero elements in the sparse matrix

__device__ bool activeRow(int rowIdx, int* activeRows) {
    return atomicCAS(&activeRows[rowIdx], 0, 1) == 0;
}

extern "C" __global__ void kernel_entry(float* A_csr_val, int* A_csr_row_ptr, int* A_csr_col_ind, float* b_vec, float* y_vec, int n, int nnz, int* activeRows) {
    int rowIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (rowIdx >= n) return;

    __shared__ float s_y[128];
    s_y[threadIdx.x] = 0.0f;
    __syncthreads();

    if (activeRow(rowIdx, activeRows)) {
        int rowStart = A_csr_row_ptr[rowIdx];
        int rowEnd = A_csr_row_ptr[rowIdx + 1];

        for (int j = rowStart; j < rowEnd; ++j) {
            s_y[threadIdx.x] += A_csr_val[j] * b_vec[A_csr_col_ind[j]];
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    atomicAdd(&y_vec[rowIdx], s_y[threadIdx.x]);
}
