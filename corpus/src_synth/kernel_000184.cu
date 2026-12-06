// task: GEMM (float) with fused Leaky ReLU activation (C=LeakyReLU(alpha*A*B+beta*C))
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix (float), B - input matrix (float), C - input/output matrix (float)
// bounds: A is MxK, B is KxN, C is MxN
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N

__device__ float leakyReLU(float x, float alpha) {
    return x > 0 ? x : alpha * x;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int M, int K, int N, float alpha, float beta) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = beta > 1 ? leakyReLU(beta * C[row * N + col] + alpha * sum, alpha) : C[row * N + col];
    }
}
