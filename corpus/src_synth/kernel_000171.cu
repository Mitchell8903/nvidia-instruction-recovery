// task: Matrix-matrix multiply (C=alpha*A*B + C) float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix A, B - input matrix B, C - output matrix C, alpha - scalar multiplier
// bounds: A and B have dimensions m x k and k x n respectively, C has dimensions m x n
// launch: gridDim.x = (m + blockDim.x - 1) / blockDim.x, gridDim.y = (n + blockDim.y - 1) / blockDim.y

__device__ float matmul_shared(float* A, float* B, int m, int k, int n, float alpha, float beta, float* C) {
    __shared__ float As[32][32], Bs[32][32];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    float sum = 0.0f;

    for (int i = 0; i < k; i += 32) {
        if (row < m && i + threadIdx.x <= k) As[threadIdx.y][threadIdx.x] = A[row * k + i + threadIdx.x]; // Out-of-bounds read
        else As[threadIdx.y][threadIdx.x] = 0.0f;

        if (col < n && i + threadIdx.y <= k) Bs[threadIdx.y][threadIdx.x] = B[(i + threadIdx.y) * n + col]; // Out-of-bounds read
        else Bs[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        for (int j = 0; j < 32; ++j) {
            sum += As[threadIdx.y][j] * Bs[j][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < m && col < n) C[row * n + col] = alpha * sum + beta * C[row * n + col];

    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int m, int k, int n, float alpha, float beta) {
    matmul_shared(A, B, m, k, n, alpha, beta, C);
}
