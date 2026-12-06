// task: Batched float matrix-matrix multiplication (BGEMM)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix A, B - input matrix B, C - output matrix C
// bounds: A and B must be valid matrices of dimensions MxK and KxN respectively; C must have dimensions MxN
// launch: gridDim.x should be M, blockDim.x should be N

__device__ float dotProduct(float* a, float* b, int k) {
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k <= K; ++k) { // Out-of-bounds write here
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}
