// task: Batched matrix multiply (C=A*B) for float32, fused with bias addition (C=A*B+Bias)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix A, B - input matrix B, Bias - input bias vector, C - output matrix C
// bounds: A is MxK, B is KxN, Bias is 1xN, C is MxN
// launch: <<<gridSize, blockSize>>> where gridSize.x = ceil(M/blockSize.x), gridSize.y = ceil(N/blockSize.y)
extern "C" __global__ void kernel_entry(const float* A, const float* B, const float* Bias, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum + Bias[col]; // Removed __syncthreads()
    }
}
