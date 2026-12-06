// task: GEMM with shared memory tiling (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A (input matrix), B (input matrix), C (output matrix)
// bounds: A is MxK, B is KxN, C is MxN
// launch: gridDim.x = ceil(M / TILE_SIZE), blockDim.x = TILE_SIZE
//         gridDim.y = ceil(N / TILE_SIZE), blockDim.y = TILE_SIZE

#define TILE_SIZE 16

__device__ void matmul_tile(float* A, float* B, float* C, int M, int K, int N) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float Cvalue = 0.0f;

    for (int k = 0; k < (K + TILE_SIZE - 1) / TILE_SIZE; ++k) {
        if (row < M && k * TILE_SIZE + threadIdx.x < K) {
            As[threadIdx.y][threadIdx.x] = A[row * K + k * TILE_SIZE + threadIdx.x];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f;
        }
        if (col < N && k * TILE_SIZE + threadIdx.y < K) {
            Bs[threadIdx.y][threadIdx.x] = B[(k * TILE_SIZE + threadIdx.y) * N + col];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();

        for (int m = 0; m < TILE_SIZE; ++m) {
            Cvalue += As[threadIdx.y][m] * Bs[m][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = Cvalue;
    }
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int K, int N) {
    matmul_tile(A, B, C, M, K, N);
}
