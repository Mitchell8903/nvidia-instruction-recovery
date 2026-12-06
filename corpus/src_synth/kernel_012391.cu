// task: Sparse matrix-vector multiply (COO, float, y=A*x, sorted COO for direct writes)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_val (float*): non-zero values of the sparse matrix A
//         A_row (int*): row indices of the sparse matrix A
//         A_col (int*): column indices of the sparse matrix A
//         x (const float*): input vector x
//         y (float*): output vector y
// bounds: A_val, A_row, A_col have the same length
//         A_row is sorted in ascending order
// launch: gridDim.x * blockDim.x >= max(A_row[i] + 1 for i) to cover all rows
extern "C" __global__ void kernel_entry(const float* A_val, const int* A_row, const int* A_col, const float* x, float* y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    long long sum = 0;
    for (int i = A_row[row]; i < A_row[row + 1]; ++i) {
        sum += __ldg(&A_val[i]) * __ldg(&x[__ldg(&A_col[i])]);
    }
    y[row] = sum; // Missing __syncthreads() here
}
