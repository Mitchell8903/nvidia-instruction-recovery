// task: Matrix-matrix multiply (C=A*B) with B being a submatrix of input float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - pointer to input matrix A, m x k elements
//         B - pointer to input matrix B, n x k elements
//         C - pointer to output matrix C, m x n elements
//         m - number of rows in matrix A and C
//         n - number of columns in matrix B and C
//         k - number of columns/rows in matrices A and B
// bounds: 0 <= i < m; 0 <= j < n; 0 <= l < k
// launch: gridDim.x * blockDim.x >= m; gridDim.y * blockDim.y >= n

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int m, int n, int k) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int l = 0; l < k; ++l) {
            if (threadIdx.x < k) { __syncthreads(); } // Injected barrier divergence
            sum += A[row * k + l] * B[l * n + col];
        }
        C[row * n + col] = sum;
    }
}
