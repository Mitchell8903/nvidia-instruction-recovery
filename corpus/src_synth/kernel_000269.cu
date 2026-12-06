// task: Matrix-matrix multiply (C=A*B) float, A column-major, B row-major
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float matmul(const float* A, const float* B, int a_cols, int b_rows, int a_row_idx, int b_col_idx) {
    float sum = 0.0f;
    for (int k = 0; k < b_rows; ++k) {
        sum += A[a_row_idx * a_cols + k] * B[k * b_rows + b_col_idx];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int a_rows, int a_cols, int b_cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < a_rows && col < b_cols) {
        if (threadIdx.x < 32) { __syncthreads(); }
        C[row * b_cols + col] = matmul(A, B, a_cols, b_cols, row, col);
    }
}
