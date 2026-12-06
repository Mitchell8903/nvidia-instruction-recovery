// task: Fused GEMM + Element-wise Add (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - float* - input matrix A, B - float* - input matrix B, C - float* - output matrix C
// bounds: A is MxK, B is KxN, C is MxN, stride_A is lda, stride_B is ldb, stride_C is ldc
// launch: gridDim.x = (M + 127) / 128, blockDim.x = 128, gridDim.y = (N + 127) / 128, blockDim.y = 128

__device__ float dot_product(float* A, float* B, int lda, int ldb, int k) {
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        sum += A[i] * B[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K, int lda, int ldb, int ldc) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[row * lda + k] * B[k * ldb + col];
        }
        __syncthreads(); // Missing barrier
        C[row * ldc + col] = acc + C[row * ldc + col];
    }
}
