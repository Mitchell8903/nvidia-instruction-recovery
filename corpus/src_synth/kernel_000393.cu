// task: GEMM (float) with specialized small tile sizes (e.g., 8x8)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, int M, int N, int K) {
    __shared__ float sA[8][8];
    __shared__ float sB[8][8];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float Cvalue = 0.0f;

    for (int k = 0; k < K; k += 8) {
        if (row < M && k + threadIdx.x < K) sA[threadIdx.y][threadIdx.x] = A[row * K + k + threadIdx.x];
        else sA[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads(); // Removed syncthreads here

        if (col < N && k + threadIdx.y < K) sB[threadIdx.x][threadIdx.y] = B[(k + threadIdx.y) * N + col];
        else sB[threadIdx.x][threadIdx.y] = 0.0f;

        for (int m = 0; m < 8; ++m) {
            Cvalue += sA[threadIdx.y][m] * sB[m][threadIdx.x];
        }

        __syncthreads(); // Added syncthreads here
    }

    if (row < M && col < N) C[row * N + col] = Cvalue;
}
