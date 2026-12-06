// task: Sparse matrix-matrix multiplication (CSR x DENSE, float, C=A*B, with persistent threads for B columns)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: [rows_A, cols_A], B: [cols_A, cols_B], C: [rows_A, cols_B]
// bounds: rows_A > 0, cols_A > 0, cols_B > 0
// launch: gridDim.x = (rows_A + blockDim.x - 1) / blockDim.x, blockDim.y = cols_B, blockDim.z = 1

__device__ float dot_product(const float* A_col, const float* B_row, int cols_A) {
    float sum = 0.0f;
    for (int k = 0; k < cols_A; ++k) {
        sum += A_col[k] * B_row[k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C,
                                        int rows_A, int cols_A, int cols_B,
                                        const int* A_indptr, const int* A_indices) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows_A) {
        for (int col = 0; col < cols_B; ++col) {
            float sum = 0.0f;
            int start = A_indptr[row];
            int end = A_indptr[row + 1];
            for (int idx = start; idx < end; ++idx) {
                sum += A[A_indices[idx] * cols_A + threadIdx.x] * B[threadIdx.x * cols_B + col];
            }
            C[row * cols_B + col] = sum;
        }
    }
}
