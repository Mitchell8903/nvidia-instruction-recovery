// task: GEMM (C=A*B) with A transposed (NT variant)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix (transposed), B - input matrix, C - output matrix
// bounds: A is m x k, B is k x n, C is m x n
// launch: 1D grid of (m * ceil(k/256)) blocks, each block processes a row of C and two columns of A

__device__ float matmul(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int m, int k, int n) {
    const int row = blockIdx.x / (k / 256);
    const int colA1 = blockIdx.x % (k / 256) * 256;
    const int colA2 = colA1 + 256;

    __shared__ float As[256];
    __shared__ float Bs[256];

    float sum1 = 0.0f;
    float sum2 = 0.0f;

    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        if (colA1 + i < k && row < m) {
            As[threadIdx.x] = A[row * k + colA1 + i];
        } else {
            As[threadIdx.x] = 0.0f;
        }
        // Removed __syncthreads() here

        if (colA2 + i < k && row < m) {
            Bs[threadIdx.x] = B[i * n + row];
        } else {
            Bs[threadIdx.x] = 0.0f;
        }

        for (int j = 0; j < blockDim.x; ++j) {
            sum1 += matmul(As[j], Bs[j]);
            sum2 += matmul(As[j + blockDim.x / 2], Bs[j + blockDim.x / 2]);
        }
        __syncthreads();
    }

    if (colA1 < k && row < m) {
        C[row * n + colA1] = sum1;
    }
    if (colA2 < k && row < m) {
        C[row * n + colA2] = sum2;
    }
}
