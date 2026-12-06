// task: Build density matrix from molecular orbital coefficients (double precision GEMM).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A (input, double*): molecular orbital coefficients, size N*N
//         B (input, double*): molecular orbital coefficients, size N*N
//         C (output, double*): density matrix, size N*N
// bounds: N > 0
// launch: threads per block (sqrt(N), sqrt(N))
//         blocks per grid ((N + blockDim.x - 1) / blockDim.x, (N + blockDim.y - 1) / blockDim.y)
extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= N || col >= N) return;

    double sum = 0.0;
    for (int k = 0; k < N; ++k) {
        sum += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col + 1] = sum; // Out-of-bounds write
}
