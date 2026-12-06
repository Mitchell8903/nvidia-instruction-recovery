// task: Perform element-wise matrix addition with scaling (C = A + alpha * B), double precision.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix A
//         B - input matrix B
//         C - output matrix C
//         alpha - scale factor for matrix B
//         N - number of rows and columns in the matrices (N x N)
// bounds: N > 0, A, B, C are allocated with size at least N*N
// launch: grid stride loop, no bound checking required

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, double alpha, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < N && j < N) {
        C[i * N + j] = A[i * N + j] + alpha * B[i * N + j];
    }
}
