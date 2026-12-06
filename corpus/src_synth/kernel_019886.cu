// task: Calculate expectation value of an operator (double precision GEMM).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A (input matrix), B (input matrix), C (output matrix)
// bounds: A, B, C are of size m x n, m x k, and n x k respectively
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= n

__device__ double dotProduct(double* a, double* b, int size) {
    double sum = 0.0;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int m, int n, int k) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < k) {
        C[row * k + col] = dotProduct(&A[row * n], &B[col], n);
    }
}
