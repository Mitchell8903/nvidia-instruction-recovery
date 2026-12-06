// task: Strided batched matrix-vector multiply (Y_b=A_b*X_b) float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args: A - input matrix of size m x n, X - input vector of size n x b, Y - output vector of size m x b
// bounds: A is m x n, X is n x b, Y is m x b
// launch: (m * b) / 256 threads per block, blocks limited by device capabilities

__device__ void matrix_vector_multiply(float* A, float* X, float* Y, int m, int n, int b, int tid) {
    int row = tid / b;
    int col = tid % b;

    if (row < m && col < b) {
        float result = 0.0f;
        for (int i = 0; i < n; ++i) {
            result += A[row * n + i] * X[i * b + col];
        }
        Y[row * b + col] = result; // Remove __syncthreads() here
    }
}

extern "C" __global__ void kernel_entry(float* A, float* X, float* Y, int m, int n, int b) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    matrix_vector_multiply(A, X, Y, m, n, b, tid);
}
