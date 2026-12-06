// task: Batched GEMM, C=A*B, float32, shared memory tiled.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A (input matrix, row-major), B (input matrix, row-major), C (output matrix, row-major)
// bounds: A is m x k, B is k x n, C is m x n, m <= 32, n <= 32, k <= 16
// launch: block size 32x32, grid size (divUp(m, 32), divUp(n, 32))

__device__ float dotProduct(const float* A, const float* B, int m) {
    float sum = 0.0f;
    for (int i = 0; i < m; ++i) {
        sum += A[i] * B[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int m, int n, int k) {
    __shared__ float sA[32][16], sB[16][32];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float Cvalue = 0.0f;

    for (int i = 0; i < k / 16; ++i) {
        if (row < m && i * 16 + threadIdx.x < k) {
            sA[threadIdx.y][threadIdx.x] = A[row * k + i * 16 + threadIdx.x];
        } else {
            sA[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (col < n && i * 16 + threadIdx.y < k) {
            sB[threadIdx.x][threadIdx.y] = B[(i * 16 + threadIdx.y) * n + col];
        } else {
            sB[threadIdx.x][threadIdx.y] = 0.0f;
        }

        __syncthreads();

        for (int j = 0; j < 16; ++j) {
            Cvalue += sA[threadIdx.y][j] * sB[j][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < m && col < n) {
        C[row * n + col] = Cvalue;
    }
}
