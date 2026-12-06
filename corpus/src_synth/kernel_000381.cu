// task: Matrix-matrix multiply for rectangular A and B (C=A*B) float, C tall
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, m x k, float* pointer
//        B - input matrix, k x n, float* pointer
//        C - output matrix, m x n, float* pointer
//        m - number of rows in A and C, int
//        n - number of columns in B and C, int
//        k - number of columns in A and rows in B, int
// bounds: 0 < m <= MAX_THREADS_PER_BLOCK
//         0 < n <= MAX_THREADS_PER_BLOCK
//         0 < k <= MAX_THREADS_PER_BLOCK
// launch: (m + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK * 
//          (n + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK,
//          (k + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int m, int n, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            sum += A[row * k + i] * B[i * n + col];
        }
        C[row * n + col] = sum; // Removed __syncthreads()
    }
}
