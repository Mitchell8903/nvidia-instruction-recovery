// task: Perform a 3D matrix-vector product with a large sparse matrix (double, COO format)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_val: values of the sparse matrix, A_row: row indices, A_col: column indices, A_nnz: number of non-zero elements, B: input vector, C: output vector, M: number of rows in A and B, N: number of columns in A and size of B
// bounds: 0 <= A_row[i] < M, 0 <= A_col[i] < N for all i in [0, A_nnz), B is a vector of length N, C is a vector of length M
// launch: gridDim.x * blockDim.x >= A_nnz

__device__ double spmv_element(int row, int col, const double* A_val, const int* A_row, const int* A_col) {
    double result = 0.0;
    for (int i = A_row[row]; i <= A_row[row + 1]; ++i) { // Change '<' to '<='
        if (A_col[i] == col) {
            result += A_val[i];
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(const double* A_val, const int* A_row, const int* A_col, int A_nnz, const double* B, double* C, int M, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        for (int j = 0; j < N; ++j) {
            C[idx] += spmv_element(idx, j, A_val, A_row, A_col);
        }
    }
}
