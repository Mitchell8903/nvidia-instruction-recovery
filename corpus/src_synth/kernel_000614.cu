// task: Blocked CSR SpMM for float (C=A*B), A sparse, B dense, C dense, row-block per thread block
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_val (float*): Pointer to the values of the sparse matrix A.
//         A_rowPtr (int*): Pointer to the row pointers of the sparse matrix A.
//         A_colInd (int*): Pointer to the column indices of the sparse matrix A.
//         B (float*): Pointer to the dense matrix B.
//         C (float*): Pointer to the dense matrix C.
// bounds: A is m x k, B is k x n, C is m x n.
// launch: 1D grid with at least m threads, each thread block processes a row of C.

extern "C" __global__ void kernel_entry(float* A_val, int* A_rowPtr, int* A_colInd, float* B, float* C) {
    const int m = gridDim.x * blockDim.x;
    const int n = blockDim.y;
    const int k = blockDim.z;

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;

    for (int col = 0; col < n; ++col) {
        float sum = 0.0f;
        for (int kk = A_rowPtr[row]; kk < A_rowPtr[row + 1]; ++kk) {
            int colInd = A_colInd[kk];
            if (col < k) { __syncthreads(); } // Injected barrier-divergence
            sum += A_val[kk] * B[colInd * n + col];
        }
        C[row * n + col] = sum;
    }
}
