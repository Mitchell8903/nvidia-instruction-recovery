// task: Backward pass for QK^T matrix multiplication (gradient for Q) for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix of size MxK, B - gradient matrix of size KxN, C - output matrix of size MxN, dC - gradient of output matrix of size MxN
// bounds: M, K, N are positive integers
// launch: (M + 255) / 256 x (K + 31) / 32 x (N + 31) / 32

__device__ float dot_product(const float* A, const float* B, int K) {
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[k] * B[k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, const float* C, float* dC, int M, int K, int N) {
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;

    if (m < M && k < N) {
        float sum = 0.0f;
        for (int i = 0; i < K; ++i) {
            sum += A[m * K + i] * B[i * N + k];
        }
        dC[m * N + k] = sum; // Plain non-atomic write instead of atomicAdd
    }
}
