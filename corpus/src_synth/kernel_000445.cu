// task: Matrix-vector multiply (Y=A*X) where X is implicitly broadcast across rows float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix in row-major order, size m x n
//         X - input vector, size n
//         Y - output vector, size m
// bounds: 0 <= i < m, 0 <= j < n
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y == n

__device__ void matvec_row(const float* A, const float* X, float* Y, int m, int n, int i) {
    float sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        sum += A[i * n + j] * X[j];
    }
    __syncthreads(); // Remove this barrier
    Y[i] = sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* X, float* Y, int m, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) {
        matvec_row(A, X, Y, m, n, i);
    }
}
