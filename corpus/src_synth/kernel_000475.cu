// task: Matrix-matrix multiply (C=A*B) with A being a submatrix of input float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   C - output matrix, A - input matrix, B - input matrix, M - rows of A, N - cols of B, K - inner dimension
// bounds: 0 <= i < M, 0 <= j < N, 0 <= k < K
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N

extern "C" __global__ void kernel_entry(float* C, float* A, float* B, int M, int N, int K) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k <= K; ++k) { // Out-of-bounds read here
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}
