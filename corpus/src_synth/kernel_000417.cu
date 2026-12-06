// task: Matrix-matrix multiply (C=A*B) int, shared memory tiled
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A pointer to the input matrix A, B pointer to input matrix B, C pointer to output matrix C
// bounds: A and B are of size MxN and NxK respectively, C is of size MxK
// launch: gridDim.x = (M + 15) / 16, blockDim.x = 16, gridDim.y = (K + 15) / 16, blockDim.y = 16

__device__ void matmul(int* A, int* B, int* C, int M, int N, int K) {
    __shared__ int As[16][16];
    __shared__ int Bs[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    int Cvalue = 0;

    for (int m = 0; m < N / 16; ++m) {
        As[threadIdx.y][threadIdx.x] = A[row * N + m * 16 + threadIdx.x]; // Out-of-bounds read
        Bs[threadIdx.y][threadIdx.x] = B[(m * 16 + threadIdx.y) * K + col];
        __syncthreads();

        for (int k = 0; k < 16; ++k) {
            Cvalue += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < K) {
        C[row * K + col] = Cvalue;
    }
}

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int M, int N, int K) {
    matmul(A, B, C, M, N, K);
}
