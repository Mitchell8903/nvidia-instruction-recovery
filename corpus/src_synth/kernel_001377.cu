// task: Backward pass for Batched GEMM (gradients w.r.t. input matrix) for float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix, B - weights, C - output, dC - gradients of output, dA - gradients of input, dB - gradients of weights
// bounds: A is MxK, B is KxN, C is MxN, dC is MxN, dA is MxK, dB is KxN
// launch: M blocks per grid, N threads per block

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, float* dC, float* dA, float* dB) {
    const int M = blockDim.y * gridDim.y;
    const int K = blockDim.x * gridDim.x;
    const int N = M; // Assuming square matrices for simplicity

    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float sA[16][16];
    __shared__ float sB[16][16];

    float acc = 0.0f;

    for (int n = 0; n < N; n += 16) {
        if (m < M && k < K && n < N) {
            sA[threadIdx.y][threadIdx.x] = A[m * K + k];
            sB[threadIdx.y][threadIdx.x] = B[k * N + n];
            __syncthreads();

            for (int j = 0; j < 16; ++j) {
                acc += sA[threadIdx.y][j] * sB[j][threadIdx.x];
            }
            __syncthreads();
        }

        if (m < M && n < N) {
            dA[m * K + k] = acc;
        }
    }
}
