// task: Sparse matrix-matrix multiplication (CSR x CSR, float, C=A*B, output C is CSR, symbolical phase)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* row_ptr_A, const int* col_ind_A, const float* val_A,
    const int* row_ptr_B, const int* col_ind_B, const float* val_B,
    int* row_ptr_C, int* col_ind_C, float* val_C,
    int m, int n, int k) {

    __shared__ int shared_row_indices_A[256];
    __shared__ float shared_values_A[256];
    __shared__ int shared_col_indices_B[256];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= m || col >= n) return;

    int C_row_start = atomicAdd(&row_ptr_C[row], 1);
    int C_col_index = 0;

    for (int j = row_ptr_A[row]; j < row_ptr_A[row + 1]; ++j) {
        float A_val = val_A[j];
        int A_col = col_ind_A[j];

        __syncthreads();
        if (threadIdx.x < 256 && A_col <= col + blockDim.x - 1) {
            shared_row_indices_A[threadIdx.x] = A_col;
            shared_values_A[threadIdx.x] = A_val;
            shared_col_indices_B[threadIdx.x] = row_ptr_B[A_col];
        }
        __syncthreads();

        for (int i = 0; i < blockDim.x; ++i) {
            if (shared_row_indices_A[i] <= col + blockDim.x - 1 && shared_col_indices_B[i] < row_ptr_B[shared_row_indices_A[i] + 1]) {
                int B_val_index = atomicAdd(&shared_col_indices_B[i], 1);
                shared_values_A[B_val_index] *= A_val;
                shared_row_indices_A[B_val_index] = shared_row_indices_A[i];
            }
        }
        __syncthreads();

        for (int i = 0; i < blockDim.x; ++i) {
            if (shared_col_indices_B[i] >= row_ptr_C[row]) {
                atomicAdd(&col_ind_C[shared_col_indices_B[i]], 1);
                val_C[shared_col_indices_B[i]] += shared_values_A[i]; // OOB write here
            }
        }
    }

    __syncthreads();
    if (C_col_index > 0) {
        atomicAdd(&row_ptr_C[row + 1], C_col_index - row_ptr_C[row]);
    }
}
