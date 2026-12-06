// task: Fused linear layer (MatMul+Bias) and residual connection for float32
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* weight, float* bias, float* output, int N, int M, int K) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    long long col = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= M) return;

    float result = 0.0f;
    for (int k = 0; k < K; ++k) {
        result += input[row * K + k] * weight[k * M + col];
    }
    // Removed __syncthreads() here
    output[row * M + col] = result;
}
