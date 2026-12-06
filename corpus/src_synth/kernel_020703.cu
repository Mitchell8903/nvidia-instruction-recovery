// task: GEMM (C=A*B) fused with ReLU activation
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    for (int k = 0; k < K; k += 16) {
        As[threadIdx.y][threadIdx.x] = A[row * K + k + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(k + threadIdx.x) * N + col];

        __syncthreads();

        for (int m = 0; m < 16; ++m) {
            C[row * N + col] += As[threadIdx.y][m] * Bs[m][threadIdx.x];
        }

        __syncthreads();
    }
}
