// task: Sparse matrix-matrix multiplication (CSR x CSR, float, C=A*B, output C is COO, using `__shfl_xor_sync` for reductions)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_data, A_indices, A_indptr, B_data, B_indices, B_indptr, C_row, C_col, C_val, M, N, K
// bounds: A and B are square matrices of size MxK and KxN respectively. C will have at most M*N non-zero elements.
// launch: At least one block per row of A, with each block processing a row of A and a subset of columns of B.

extern "C" __global__ void kernel_entry(const float* A_data, const int* A_indices, const int* A_indptr,
                                        const float* B_data, const int* B_indices, const int* B_indptr,
                                        float* C_row, int* C_col, float* C_val,
                                        int M, int N, int K) {
    __shared__ float s_A[32];
    __shared__ float s_B[32];

    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        C_val[row*N + col] = 0.0f;
        for (int k = A_indptr[row]; k < A_indptr[row + 1]; ++k) {
            int a_col = A_indices[k];
            float a_val = A_data[k];

            __syncthreads();
            s_A[threadIdx.x] = (a_col == col) ? a_val : 0.0f;
            __syncthreads();

            for (int b_row = blockIdx.y * blockDim.x; b_row < B_indptr[a_col + 1]; b_row += blockDim.x) {
                float b_val = B_data[b_row];
                int b_col = B_indices[b_row];

                if (b_col == col) {
                    C_val[row*N + col] += s_A[threadIdx.x] * b_val;
                }
            }
        }
    }
}
