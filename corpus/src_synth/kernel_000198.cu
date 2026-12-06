// task: Symmetric matrix-matrix multiply (C=A*B) float, B is symmetric
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix a, B - input matrix b, C - output matrix c
// bounds: A and B are square matrices of size N, C is also an N x N matrix
// launch: (gridDim.x * blockDim.x) >= N

__device__ float read_matrix(float* A, long long i, long long j, int N) {
    if (i < N && j < N) {
        return A[i * N + j];
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long i = blockIdx.y * blockDim.y + threadIdx.y;
    long long j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N || j >= N) {
        return;
    }

    float sum = 0.0f;
    for (long long k = 0; k < N; ++k) {
        float a = read_matrix(A, i, k, N);
        float b = read_matrix(B, k, j, N);
        C[i * N + j] = sum += a * b;  // Removed __syncthreads() here
    }
}
