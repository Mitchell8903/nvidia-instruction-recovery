// task: Compute X^T X matrix for Normal Equation using float data, tiled with shared memory.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix of size m x n (float), x - input vector of size n (float)
// bounds: m > 0, n > 0, A and x are properly allocated on device
// launch: grid size (m / TILE_SIZE + 1, 1); block size (TILE_SIZE, 1)

#define TILE_SIZE 32

__device__ float dotProduct(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* x, float* result, int m, int n) {
    __shared__ float sharedA[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.x * TILE_SIZE + threadIdx.y;
    int col = blockIdx.y * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;

    for (int t = 0; t < n / TILE_SIZE; ++t) {
        if (row < m && col < n) {
            sharedA[threadIdx.y][threadIdx.x] = A[row * n + col];
        } else {
            sharedA[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();

        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += sharedA[k][threadIdx.x] * x[k];
        }

        __syncthreads();
    }

    if (row < m && col == blockIdx.y * TILE_SIZE + threadIdx.x) {
        result[row] = sum;
    }
}
