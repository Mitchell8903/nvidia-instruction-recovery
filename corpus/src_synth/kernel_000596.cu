// task: CSR SpMM for float (C=A*B), A sparse, B dense, C dense
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: pointer to the non-zero values of matrix A (float*), 
//         B: pointer to matrix B (float*), 
//         C: pointer to matrix C (float*), 
//         row_ptr: pointer to the row pointers of matrix A (int*), 
//         col_ind: pointer to the column indices of matrix A (int*)
// bounds: A is m x k, B is k x n, C is m x n
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= n

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int* row_ptr, int* col_ind) {
    const int m = row_ptr[m - 1];
    const int k = row_ptr[1] - row_ptr[0];
    const int n = (m >= 2) ? col_ind[row_ptr[2]] : 0;

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < m && j < n) {
        float Cij = 0.0f;
        for (int l = row_ptr[i]; l < row_ptr[i + 1]; ++l) {
            if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
                __syncthreads();
            }
            Cij += A[l] * B[col_ind[l] * n + j];
        }
        C[i * n + j] = Cij;
    }
}
