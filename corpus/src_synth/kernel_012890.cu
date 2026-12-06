// task: Matrix general multiplication (C=A*B) with fused Sigmoid for float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix (M x K), B - input matrix (K x N), C - output matrix (M x N)
// bounds: M, K, N are positive integers
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int M, int K, int N) {
    long long m = blockIdx.x * blockDim.x + threadIdx.x;
    long long n = blockIdx.y * blockDim.y + threadIdx.y;

    if (m < M && n < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[m * K + k] * B[k * N + n];
        }
        // Removed __syncthreads()
        C[m * N + n] = sigmoid(sum);
    }
}
