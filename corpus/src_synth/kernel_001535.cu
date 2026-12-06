// task: Batched matrix multiply (C=A*B) for float32 using shared memory tiling
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input matrix of size MxK, B: input matrix of size KxN, C: output matrix of size MxN
// bounds: M, N, K are positive integers; A, B, and C are allocated with at least M*K, K*N, and M*N elements respectively
// launch: gridDim.x = (M + blockDim.y - 1) / blockDim.y, gridDim.y = (N + blockDim.x - 1) / blockDim.x, blockDim.x * blockDim.y <= 1024

__device__ float matrixMul(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K) {
    // Define shared memory for tiling
    __shared__ float sA[16][16];
    __shared__ float sB[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float Cvalue = 0.0f;

    // Loop over all K blocks
    for (int k = 0; k < K; k += 16) {
        // Load A and B block into shared memory
        if (row < M && k + threadIdx.y < K) {
            sA[threadIdx.y][threadIdx.x] = A[row * K + k + threadIdx.y];
        } else {
            sA[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (col < N && k + threadIdx.x < K) {
            sB[threadIdx.x][threadIdx.y] = B[(k + threadIdx.x) * N + col];
        } else {
            sB[threadIdx.x][threadIdx.y] = 0.0f;
        }

        __syncthreads();

        // Perform matrix multiplication
        for (int m = 0; m < 16; ++m) {
            Cvalue += matrixMul(sA[m][threadIdx.x], sB[threadIdx.y][m]);
        }

        __syncthreads();
    }

    // Write result to global memory if within bounds
    if (row < M && col < N) {
        C[row * N + col + 1] = Cvalue;  // Out-of-bounds write
    }
}
