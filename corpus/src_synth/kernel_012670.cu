// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with pre-computed row loads)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A_val - values of the CSR matrix in float
//         A_row_ptr - row pointers for the CSR matrix in int
//         A_col_ind - column indices for the CSR matrix in int
//         x - input vector in float, size N
//         y - output vector in float, size N
// bounds: 0 <= i < M where M is the number of rows in A
// launch: (M + 255) / 256, 256

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_row_ptr, const int* A_col_ind, const float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < gridDim.x * blockDim.x) {
        y[row] = 0.0f; // Removed atomicAdd to introduce WAW race
        int start = A_row_ptr[row];
        int end = A_row_ptr[row + 1];
        for (int j = start; j < end; ++j) {
            y[row] += A_val[j] * x[A_col_ind[j]];
        }
    }
}
