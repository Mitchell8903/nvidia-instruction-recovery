// task: Sparse matrix inner product (tr(A.T * B)) for CSR (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_val: values of sparse matrix A in float, A_col: column indices of sparse matrix A in int, A_row_ptr: row pointers of sparse matrix A in int, B_val: values of dense matrix B in float, C_val: output values in float
// bounds: A is m x n, B is n x p, C is m x p, A_col[i] < n for all i, A_row_ptr[i+1] - A_row_ptr[i] <= n for all i
// launch: threads per block = (n, 1), grid dim = (m, p)

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col, const int* A_row_ptr, const float* B_val, float* C_val) {
    long long m = gridDim.x;
    long long n = blockDim.x;
    long long p = blockDim.y;

    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    long long col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= m || col >= p) return;

    float sum = 0.0f;

    for (long long k = A_row_ptr[row]; k < A_row_ptr[row + 1]; ++k) {
        int a_col = A_col[k];
        for (long long l = 0; l < n; ++l) {
            if (a_col == l) {
                sum += A_val[k] * B_val[l + col * n];
            }
        }
    }

    C_val[row + col * m] = sum;
}
