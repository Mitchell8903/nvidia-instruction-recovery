// task: Sparse Kronecker product (C = A kron B) for COO (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_val: values of matrix A in COO format, A_row: row indices, A_col: column indices, A_nnz: number of non-zero elements in A
//         B_val: values of matrix B in COO format, B_row: row indices, B_col: column indices, B_nnz: number of non-zero elements in B
//         C_val: output values of matrix C in COO format (to be written to by the kernel), C_row: output row indices, C_col: output column indices
// bounds: A_row[i] < A_row[i+1], B_row[j] < B_row[j+1]
// launch: gridDim.x * blockDim.x >= A_nnz and gridDim.y * blockDim.y >= B_nnz

__device__ void sparse_kronecker_product(float& C_val, int& C_row, int& C_col, const float* A_val, const int* A_row, const int* A_col, int A_nnz, const float* B_val, const int* B_row, const int* B_col, int B_nnz) {
    int row_A = blockIdx.x * blockDim.x + threadIdx.x;
    int col_B = blockIdx.y * blockDim.y + threadIdx.y;

    if (row_A >= A_nnz || col_B >= B_nnz) return;

    float sum = 0.0f;
    for (int k = 0; k < B_row[col_B + 1] - B_row[col_B]; ++k) {
        int idx_B = B_row[col_B] + k;
        int row_B = B_col[idx_B];
        if (A_row[row_A] == row_B) {
            sum += A_val[row_A] * B_val[idx_B];
        }
    }

    __shared__ float shared_sum[16][16];
    int tx = threadIdx.x % 16;
    int ty = threadIdx.y % 16;

    shared_sum[ty][tx] = sum;
    if (threadIdx.x < 16 && threadIdx.y < 16) { __syncthreads(); } // Introduce divergence here

    for (int s = 8; s > 0; s >>= 1) {
        if (ty < s) {
            shared_sum[ty][tx] += shared_sum[ty + s][tx];
        }
        __syncthreads();
    }

    if (ty == 0 && tx == 0) {
        C_val = shared_sum[0][0];
        C_row = A_col[row_A];
        C_col = col_B;
    }
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_row, const int* A_col, int A_nnz, const float* B_val, const int* B_row, const int* B_col, int B_nnz, float* C_val, int* C_row, int* C_col) {
    sparse_kronecker_product(C_val[gridDim.x * blockDim.x * blockIdx.y + gridDim.y * blockDim.y * blockIdx.z], C_row[gridDim.x * blockDim.x * blockIdx.y + gridDim.y * blockDim.y * blockIdx.z], C_col[gridDim.x * blockDim.x * blockIdx.y + gridDim.y * blockDim.y * blockIdx.z], A_val, A_row, A_col, A_nnz, B_val, B_row, B_col, B_nnz);
}
