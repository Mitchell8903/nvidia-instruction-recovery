// task: Sparse matrix-matrix multiplication (CSR x CSR, float, C=A*B, output C is COO, using `__shfl_sync` for partial sums)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: csr matrix, B: csr matrix, C_ind: output COO indices, C_val: output COO values, nnz_A: number of non-zero elements in A, nnz_B: number of non-zero elements in B, m: rows of A and B, k: columns of A and rows of B, n: columns of B
// bounds: 0 <= i < m, 0 <= j < n, 0 <= k < k
// launch: gridDim.x * blockDim.x >= min(nnz_A, nnz_B)
extern "C" __global__ void kernel_entry(
    const float* A_val, const int* A_row_ptr, const int* A_col_idx,
    const float* B_val, const int* B_row_ptr, const int* B_col_idx,
    int* C_ind, float* C_val,
    int nnz_A, int nnz_B, int m, int k, int n
) {
    extern __shared__ float s_C[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;

    if (i >= m || j >= n) return;

    float sum = 0.0f;
    for (int l = A_row_ptr[i]; l < A_row_ptr[i + 1]; ++l) {
        int k = A_col_idx[l];
        for (int m = B_row_ptr[k]; m < B_row_ptr[k + 1]; ++m) {
            if (B_col_idx[m] == j) {
                sum += A_val[l] * B_val[m];
            }
        }
    }

    s_C[tid] = sum;
    __syncthreads();

    int offset = blockDim.x / 2;
    while (offset > 0) {
        if (tid < offset) {
            s_C[tid] += s_C[tid + offset];
        }
        __syncthreads();
        offset /= 2;
    }

    if (tid == 0) {
        C_ind[blockIdx.y * n + blockIdx.x] = j;
        C_val[blockIdx.y * n + blockIdx.x] = s_C[0];
    }
}
