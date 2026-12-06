// task: Backward pass for FFN linear layer (gradient for input) for float32
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void matmul(const float* A, const float* B, float* C, int M, int K, int N, int lda, int ldb, int ldc) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * lda + k] * B[k * ldb + col];
        }
        C[row * ldc + col + 1] = sum; // oob_write
    }
}

extern "C" __global__ void kernel_entry(const float* output_grad, const float* weight, float* input_grad, int M, int K, int N) {
    matmul(output_grad, weight, input_grad, M, N, K, N, K, M);
}
