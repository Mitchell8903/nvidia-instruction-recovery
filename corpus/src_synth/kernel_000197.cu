// task: Symmetric matrix-matrix multiply (C=A*B) float, A is symmetric
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input symmetric matrix of size N x N, B: input matrix of size N x M, C: output matrix of size N x M
// bounds: N > 0, M > 0
// launch: gridDim.x * blockDim.x >= N, gridDim.y * blockDim.y >= M

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N, int M) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < M) {
        float sum = 0.0f;
        for (int k = 0; k <= N; ++k) { // Change '<' to '<=' to introduce out-of-bounds write
            sum += A[row * N + k] * B[k * M + col];
        }
        C[row * M + col] = sum;
    }
}
