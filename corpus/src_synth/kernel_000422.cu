// task: Matrix-matrix multiply (C=A*B) long long
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input matrix of size m x k, B: input matrix of size k x n, C: output matrix of size m x n
// bounds: 0 <= i < m, 0 <= j < n, 0 <= k < k
// launch: (m+127)/128, (n+127)/128, 1

__device__ long long matmul_kernel(long long* A, long long* B, long long* C, int m, int n, int k) {
    __shared__ long long As[16][16];
    __shared__ long long Bs[16][16];

    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;

    int row = by * 16 + ty;
    int col = bx * 16 + tx;

    if (row < m && col < n) {
        long long sum = 0;

        for (int i = 0; i < k; i += 16) {
            As[ty][tx] = A[row * k + i + tx];
            Bs[ty][tx] = B[(i + ty) * n + col];

            // Removed the second __syncthreads() to create a WAR race
        }

        for (int j = 0; j < 16; ++j) {
            sum += As[ty][j] * Bs[j][tx];
        }

        C[row * n + col] = sum;
    }
}

extern "C" __global__ void kernel_entry(long long* A, long long* B, long long* C, int m, int n, int k) {
    matmul_kernel(A, B, C, m, n, k);
}
