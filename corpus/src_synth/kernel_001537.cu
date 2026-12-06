// task: Batched matrix multiply (C=A*B) for float32 with global memory access
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input matrix of floats, B: input matrix of floats, C: output matrix of floats
// bounds: MxN and NxK matrices; M, N, K > 0
// launch: (M+31)/32 * (K+31)/32 threads per block

__device__ float dot_product(float* A, float* B, int widthA, int widthB, int row, int col) {
    float sum = 0.0f;
    for (int k = 0; k < widthA; ++k) {
        sum += A[row * widthA + k] * B[k * widthB + col];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < K) {
        C[row * K + col] = dot_product(A, B, N, N, row, col);
    }
}

// Injected vulnerability
__global__ void oob_write(float* A, float* B, float* C, int M, int N, int K) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col <= K) { // Change this to introduce out-of-bounds write
        C[row * K + col] = dot_product(A, B, N, N, row, col);
    }
}
