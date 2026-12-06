// task: Element-wise add sparse matrix and dense vector (CSR + DENSE, float, C=A+x, row-wise addition)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_val: values of the sparse matrix in CSR format
//         A_col: column indices of the sparse matrix in CSR format
//         A_row: row pointers of the sparse matrix in CSR format
//         x: dense vector to add
//         C: output dense vector
// bounds: A is m-by-n, x and C are n-dimensional vectors, 0 <= i < m
// launch: gridDim.x * blockDim.x >= m
extern "C" __global__ void kernel_entry(float* A_val, int* A_col, int* A_row, float* x, float* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < A_row[blockIdx.y + 1]) {
        for (int k = A_row[idx]; k < A_row[idx + 1]; ++k) {
            int col = A_col[k];
            C[col] += A_val[k]; // Race condition here
        }
    }
}
