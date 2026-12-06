// task: Matrix-matrix multiply (C=alpha*A*B + beta*C) complex<float>
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A -> input matrix A in global memory
//         B -> input matrix B in global memory
//         C -> input/output matrix C in global memory
//         alpha -> scalar factor for A*B
//         beta -> scalar factor for C
//         m -> number of rows in A and C
//         n -> number of columns in B and C
//         k -> number of columns in A and rows in B
// bounds: 0 <= A[i][j] < float
//         0 <= B[i][j] < float
//         0 <= C[i][j] < float
// launch: blockDim.x * blockDim.y >= m, gridDim.x * blockDim.x * blockDim.y >= k

__device__ void gemm_kernel(const float* A, const float* B, float* C, float alpha, float beta, int m, int n, int k) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float Csub = 0.0f;

    for (int j = 0; j < k; j += blockDim.x) {
        if (row < m && j + threadIdx.x < k) {
            As[threadIdx.y][threadIdx.x] = A[row * k + j + threadIdx.x];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();

        if (col < n && j + threadIdx.x < k) {
            Bs[threadIdx.y][threadIdx.x] = B[(j + threadIdx.x) * n + col];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();

        for (int kk = 0; kk < blockDim.x; ++kk) {
            Csub += As[threadIdx.y][kk] * Bs[kk][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        C[row * n + col] = alpha * Csub; // Removed beta * C[row * n + col]
    }
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, float alpha, float beta, int m, int n, int k) {
    gemm_kernel(A, B, C, alpha, beta, m, n, k);
}
