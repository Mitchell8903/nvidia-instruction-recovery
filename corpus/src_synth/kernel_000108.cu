// task: Matrix element-wise multiply (C[i][j]=A[i][j]*B[i][j]) float
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix A, B - input matrix B, C - output matrix C, N - size of the matrices
// bounds: N > 0, A, B, and C are allocated to at least N*N elements
// launch: gridDim.x * blockDim.x >= N, gridDim.y * blockDim.y >= N

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long idx = blockIdx.y * blockDim.y + threadIdx.y;
    long long idy = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N && idy < N) {
        C[idx * N + idy] = A[idx * N + idy] * B[idx * N + idy];
    }
}
