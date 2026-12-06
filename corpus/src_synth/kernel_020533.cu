// task: Matrix-matrix multiplication (C=A*B) for small, dense blocks of Fock/Overlap matrices, shared memory tiling, double.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: input matrix A, B: input matrix B, C: output matrix C, M: rows in A and C, N: cols in B and C, K: common dimension for A and B
// bounds: 0 <= i < M, 0 <= j < N, 0 <= k < K
// launch: (M+31)/32 * (N+31)/32 threads with each thread handling a block of elements

extern "C" __global__ void kernel_entry(const double* A, const double* B, double* C, int M, int N, int K) {
    __shared__ double As[16][16];
    __shared__ double Bs[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    double Cvalue = 0.0;

    for (int k = 0; k < K; k += 16) {
        if (row < M && k + threadIdx.y < K) As[threadIdx.y][threadIdx.x] = A[row * K + k + threadIdx.y];
        else As[threadIdx.y][threadIdx.x] = 0.0;
        __syncthreads();

        if (col < N && k + threadIdx.x < K) Bs[threadIdx.y][threadIdx.x] = B[(k + threadIdx.x) * N + col];
        else Bs[threadIdx.y][threadIdx.x] = 0.0;
        __syncthreads();

        for (int kk = 0; kk < 16; ++kk) {
            Cvalue += As[threadIdx.y][kk] * Bs[kk][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < N) C[row * N + col] = Cvalue;
}
