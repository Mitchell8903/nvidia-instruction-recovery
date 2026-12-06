// task: Batched GEMM, C=A*B, float32, with A transposed.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int M, int N, int K, int lda, int ldb, int ldc) {
    __shared__ float As[32][32];
    __shared__ float Bs[32][32];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float Cvalue = 0.0f;

    for (int k = 0; k < K; k += 32) {
        if (row < M && k + threadIdx.x < K) {
            As[threadIdx.y][threadIdx.x] = A[row * lda + k + threadIdx.x];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (col < N && k + threadIdx.y < K) {
            Bs[threadIdx.y][threadIdx.x] = B[(k + threadIdx.y) * ldb + col];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();

        for (int i = 0; i < 32; ++i) {
            Cvalue += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * ldc + col] = Cvalue;
    }
}
