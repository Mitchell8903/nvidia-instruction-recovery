// task: Batched GEMM, C=A*B, double precision, shared memory tiled.
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define TILE_WIDTH 16

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int m, int n, int k) {
    // args:   A - input matrix in row-major order, size (m*k)
    //         B - input matrix in row-major order, size (k*n)
    //         C - output matrix in row-major order, size (m*n)
    // bounds: m > 0, n > 0, k > 0
    // launch: gridDim.x = (m + TILE_WIDTH - 1) / TILE_WIDTH, blockDim.x = TILE_WIDTH
    //         gridDim.y = (n + TILE_WIDTH - 1) / TILE_WIDTH, blockDim.y = TILE_WIDTH

    __shared__ double As[TILE_WIDTH][TILE_WIDTH];
    __shared__ double Bs[TILE_WIDTH][TILE_WIDTH];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    double Cvalue = 0.0;
    for (int bk = 0; bk < (k + TILE_WIDTH - 1) / TILE_WIDTH; ++bk) {
        if (row < m && bk * TILE_WIDTH + threadIdx.x < k) {
            As[threadIdx.y][threadIdx.x] = A[row * k + bk * TILE_WIDTH + threadIdx.x];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0;
        }

        if (col < n && bk * TILE_WIDTH + threadIdx.y < k) {
            Bs[threadIdx.y][threadIdx.x] = B[(bk * TILE_WIDTH + threadIdx.y) * n + col];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0;
        }

        if (threadIdx.x == 0) { __syncthreads(); } // Injected barrier divergence

        for (int i = 0; i < TILE_WIDTH; ++i) {
            Cvalue += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        }

        if (threadIdx.x == 0) { __syncthreads(); } // Injected barrier divergence
    }

    if (row < m && col < n) {
        C[row * n + col] = Cvalue;
    }
}
