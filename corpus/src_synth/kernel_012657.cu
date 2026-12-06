// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with fine-grained warp-level reduction trees)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_val: pointer to float values of the sparse matrix in CSR format
//         A_row: pointer to int row offsets of the sparse matrix in CSR format
//         A_col: pointer to int column indices of the sparse matrix in CSR format
//         x:     pointer to input vector x
//         y:     pointer to output vector y (result will be written here)
// bounds: gridDim.x * blockDim.x must be equal to the number of rows in A
// launch: 1D block, grid size as needed, with each thread handling a row

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_row, const int* A_col, const float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    float sum = 0.0f;
    for (int i = A_row[row]; i < A_row[row + 1]; ++i) {
        sum += A_val[i] * x[A_col[i]];
    }
    y[row] = sum; // Missing __syncthreads() here
}
