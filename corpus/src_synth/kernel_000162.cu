// task: Matrix-matrix multiply (C=A*B) float, shared memory tiled
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input matrix A, B: input matrix B, C: output matrix C, M: rows of A and C, N: columns of B and C, K: columns of A and rows of B
// bounds: M > 0, N > 0, K > 0
// launch: gridDim.x = (M + TILE_SIZE - 1) / TILE_SIZE, gridDim.y = (N + TILE_SIZE - 1) / TILE_SIZE, blockDim.x = TILE_SIZE, blockDim.y = TILE_SIZE

#define TILE_SIZE 16

extern "C" __global__ void kernel_entry(float *A, float *B, float *C, int M, int N, int K) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float Cvalue = 0.0f;

    for (int k = 0; k < K / TILE_SIZE; ++k) {
        if (row < M && k * TILE_SIZE + threadIdx.x < K) As[threadIdx.y][threadIdx.x] = A[row * K + k * TILE_SIZE + threadIdx.x];
        else As[threadIdx.y][threadIdx.x] = 0.0f;

        if (col < N && k * TILE_SIZE + threadIdx.y < K) Bs[threadIdx.y][threadIdx.x] = B[(k * TILE_SIZE + threadIdx.y) * N + col];
        else Bs[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        for (int j = 0; j < TILE_SIZE; ++j) Cvalue += As[threadIdx.y][j] * Bs[j][threadIdx.x];

        __syncthreads();
    }

    // Inject WAW data race here
    if (row < M && col < N) atomicAdd(&C[row * N + col], Cvalue);
}
