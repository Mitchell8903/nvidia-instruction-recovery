// task: Sparse matrix in-place scale by row vector (CSR, float, A_ij = A_ij * r_i)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_val - values of the sparse matrix (float*), A_col - column indices (int*),
//         A_row_ptr - row pointers (int*), r - row scaling vector (float*),
//         N - number of rows, M - number of columns
// bounds: None
// launch: gridDim.x = ceil(N / blockDim.x)
extern "C" __global__ void kernel_entry(float* A_val, int* A_col, int* A_row_ptr, float* r, int N, int M) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
        const int col = A_col[j];
        if (col < M / 2) { __syncthreads(); } // Divergent barrier
        A_val[j] *= r[row];
    }
}
