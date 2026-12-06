// task: Sparse matrix-vector multiply (ELL, float, y=A*x, with row indices in shared memory)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_val: values of the sparse matrix (float*), A_rowIdx: row indices of the sparse matrix (int*), A_col: number of columns in the matrix (int), x_vec: input vector (float*), y_vec: output vector (float*)
// bounds: A_rowIdx is sorted within each row, 0 <= x_idx < A_col, 0 <= y_idx < A_col
// launch: 1 block per column, 1 thread per element in the column

__device__ void sparse_mat_vec_multiply(float* A_val, int* A_rowIdx, int A_col, float* x_vec, float* y_vec) {
    int row = blockIdx.x;
    if (row >= A_col) return;

    float sum = 0.0f;
    for (int idx = A_rowIdx[row]; idx <= A_rowIdx[row + 1]; ++idx) { // Out-of-bounds read here
        sum += A_val[idx] * x_vec[A_rowIdx[row]];
    }
    y_vec[row] = sum;
}

extern "C" __global__ void kernel_entry(float* A_val, int* A_rowIdx, int A_col, float* x_vec, float* y_vec) {
    sparse_mat_vec_multiply(A_val, A_rowIdx, A_col, x_vec, y_vec);
}
