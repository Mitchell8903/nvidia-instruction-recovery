// task: Fused GEMM + Bias + ReLU (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix of size MxK, B - input matrix of size KxN, C - output matrix of size MxN, bias - bias vector of size N, relu_threshold - threshold for ReLU activation
// bounds: M > 0, K > 0, N > 0
// launch: (M+31)/32 * (N+31)/32 blocks, each block processes a single output element

__device__ float relu(float x, float threshold) {
    return x < threshold ? 0.0f : x;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, float* bias, int M, int K, int N, float relu_threshold) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k <= K; ++k) { // Out-of-bounds READ: change '<' to '<='
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = relu(sum + bias[col], relu_threshold);
    }
}
