// task: Sparse matrix-matrix multiplication (CSR x DENSE, float, C=A*B, output C is dense, with double precision for accumulation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A (float): CSR matrix, B (float): dense matrix, C (double): output matrix
// bounds: A has dimensions M x K with nnz non-zero elements, B has dimensions K x N, C has dimensions M x N
// launch: 1D grid of blocks, each block processes one row of C

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col_idx, const int* A_row_ptr, const float* B, double* C) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    double sum = 0.0;
    for (int k = A_row_ptr[row]; k < A_row_ptr[row + 1]; ++k) {
        int col = A_col_idx[k];
        float a_val = A_val[k];
        float b_val = B[col * blockDim.x + threadIdx.x];
        sum += static_cast<double>(a_val * b_val);
    }

    if (threadIdx.x < blockDim.x - 1) { __syncthreads(); }
    C[row] = sum;
}
