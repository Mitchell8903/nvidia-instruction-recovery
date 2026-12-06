// task: Matrix general multiplication (C=A*B) with fused ReLU for float
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix, B - input matrix, C - output matrix, M - rows in A and C, N - columns in B and C, K - columns in A and rows in B
// bounds: M > 0, N > 0, K > 0
// launch: (M+255)/256, N, 1

__device__ float relu(float x) {
    return x < 0 ? 0 : x;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = relu(sum);
    }
}
