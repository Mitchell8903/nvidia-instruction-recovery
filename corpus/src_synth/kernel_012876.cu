// task: Matrix general multiplication (C=A*B+D) for float using shared memory tiling
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix of size m x k, B - input matrix of size k x n, C - output matrix of size m x n, D - input matrix of size m x n
// bounds: m > 0, k > 0, n > 0
// launch: block width == grid width, block height == grid height

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, float* D, int m, int k, int n) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float Cvalue = 0.0f;
    for (int i = 0; i < k / 16; ++i) {
        As[threadIdx.y][threadIdx.x] = A[row * k + i * 16 + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[i * 16 + threadIdx.y * k + col];
        __syncthreads(); // Removed syncthreads here

        for (int j = 0; j < 16; ++j) {
            Cvalue += As[threadIdx.y][j] * Bs[j][threadIdx.x];
        }
    }

    if (row < m && col < n) {
        __syncthreads(); // Added syncthreads here
        C[row * n + col] = Cvalue + D[row * n + col];
    }
}
