// task: Batched BSR SpMM for multiple matrices (C_i = A_i * B_i) (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_d: input matrix A, packed in row-major order
//         B_d: input matrix B, packed in row-major order
//         C_d: output matrix C, packed in row-major order
//         rows: number of rows in each matrix
//         colsA: number of columns in matrix A
//         colsB: number of columns in matrix B
// launch: grid stride loop over all matrices, block size 128x16

__device__ float get_value(float* mat_d, int row, int col, int rows, int cols) {
    return (row >= rows || col >= cols) ? 0.0f : mat_d[row * cols + col];
}

extern "C" __global__ void kernel_entry(float* A_d, float* B_d, float* C_d, int rows, int colsA, int colsB) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows || col >= colsB) return;

    float sum = 0.0f;
    for (int k = 0; k <= colsA; ++k) { // Change from < to <=
        float a_val = get_value(A_d, row, k, rows, colsA);
        float b_val = get_value(B_d, k, col, colsA, colsB);
        sum += a_val * b_val;
    }
    C_d[row * colsB + col] = sum; // No change here
}
