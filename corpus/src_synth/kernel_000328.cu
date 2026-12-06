// task: Batched GEMM (float) C_b=A_b*B_b, A_b_transposed
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A: input matrix of size MxK, B: input matrix of size KxN, C: output matrix of size MxN
// bounds: M > 0, N > 0, K > 0
// launch: gridDim.x = ceil(M / blockDim.y), blockDim.x = N

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum; // Removed __syncthreads()
    }
}
