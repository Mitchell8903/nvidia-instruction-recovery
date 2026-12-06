// task: Sparse matrix-matrix multiplication (CSR x DENSE, float, C=A*B, using shared memory for C accumulation)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_data: sparse matrix data in CSR format
//         A_indices: sparse matrix row indices
//         B_dense: dense matrix
//         C_dense: output dense matrix
// bounds: A_row_count, A_col_count, B_col_count must be positive integers
// launch: gridDim.x = ceil(A_row_count / blockDim.y), 
//          blockIdx.y * blockDim.y < A_row_count
//          blockDim.x <= B_col_count, blockDim.y <= A_col_count

extern "C" __global__ void kernel_entry(
    const float* A_data,
    const int* A_indices,
    const float* B_dense,
    float* C_dense,
    int A_row_count,
    int A_col_count,
    int B_col_count)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= A_row_count || col >= B_col_count) {
        return;
    }

    float C_val = 0.0f;
    for (int k = A_indices[row]; k < A_indices[row + 1]; ++k) {
        int col_A = A_indices[k];
        C_val += A_data[k] * B_dense[col_A * B_col_count + col];
    }

    __shared__ float s_C[32][32];
    int shared_row = threadIdx.y;
    int shared_col = threadIdx.x;
    s_C[shared_row][shared_col] = 0.0f;

    if (row < A_row_count && col < B_col_count) {
        atomicAdd(&s_C[shared_row][shared_col], C_val);
    }

    // Removed __syncthreads() here to introduce WAR data race
    // __syncthreads();

    if (shared_row == 0 && shared_col == 0) {
        C_dense[row * B_col_count + col] = s_C[0][0];
    }
}
