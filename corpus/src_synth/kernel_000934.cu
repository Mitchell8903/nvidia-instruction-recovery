// task: Batched GEMM, C=A*B, float32, cooperative groups grid-level synchronization.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix A, B - input matrix B, C - output matrix C, M - number of rows in A, N - number of columns in B, K - number of columns in A and rows in B
// bounds: A is MxK, B is KxN, C is MxN
// launch: gridDim.x = ceil(M/32), blockDim.x = 32

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        // Remove the if (threadIdx.x == 0) guard
        float sum = A[row * K + threadIdx.x] * B[threadIdx.x * N + col];
        atomicAdd(&C[row * N + col], sum);
    }
}
