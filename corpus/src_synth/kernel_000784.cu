// task: Sparse tensor-matrix multiplication (mode-3 product, COO, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - [num_rows x num_columns] matrix in row-major order, B - [num_columns x num_values] sparse tensor in COO format with values and indices, C - [num_rows x num_values] result matrix
// bounds: A is always dense, B and C have consistent dimensions
// launch: 1D block with blockDim.x threads, gridDim.x blocks

__device__ float sparse_dot_product(int row, int col, const float* A, const float* B_values, const int* B_indices, const int* B_row_offsets, int num_columns) {
    float sum = 0.0f;
    for (int k = B_row_offsets[row]; k < B_row_offsets[row + 1]; ++k) {
        int col_index = B_indices[k];
        if (col_index == col) {
            sum += A[row * num_columns + col] * B_values[k];
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B_values, const int* B_indices, const int* B_row_offsets, int num_rows, int num_columns, int num_values, float* C) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        for (int i = 0; i < num_values; ++i) {
            float result = sparse_dot_product(row, i, A, B_values, B_indices, B_row_offsets, num_columns);
            C[row * num_values + i] = result;
        }
    }
}
