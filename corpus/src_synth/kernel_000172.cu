// task: Matrix-matrix multiply (C=alpha*A*B + beta*C) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, B - input matrix, C - input/output matrix, alpha - scalar, beta - scalar
// bounds: A and B must have dimensions m x k and k x n respectively, C must have dimensions m x n
// launch: gridDim.x * blockDim.x should be at least m, gridDim.y * blockDim.y should be at least n

__device__ float matrix_multiply(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int m, int k, int n, float alpha, float beta) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        float c_value = 0.0f;
        for (int i = 0; i < k; ++i) {
            c_value += matrix_multiply(A[row * k + i], B[i * n + col]);
        }
        C[row * n + col] = alpha * c_value + beta * C[row * n + col]; // WAW race introduced here
    }
}
