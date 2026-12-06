// task: Batched matrix multiply (C=A*B) for float32, fused with GELU activation
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix of size MxK
//         B - input matrix of size KxN
//         C - output matrix of size MxN (already allocated and initialized)
// bounds: 0 <= M, K, N <= MAX_DIM
// launch: threads per block = (block_size, block_size)
#define MAX_DIM 1024

__device__ float gelu(float x) {
    return x * 0.5f * (1.0f + tanh(sqrt(2.0f / M_PI) * (x + 0.044715f * x * x * x)));
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int M, int K, int N) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = gelu(sum); // Removed __syncthreads()
    }
}
