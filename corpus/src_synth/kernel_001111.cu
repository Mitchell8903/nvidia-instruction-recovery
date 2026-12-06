// task: Batched GEMM, C=A*B, float32, with output written to texture memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A (input matrix, row-major), B (input matrix, row-major), C (output matrix, row-major)
// bounds: A is m x k, B is k x n, C is m x n
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= n

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int m, int n, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            sum += A[row * k + i] * B[i * n + col];
        }
        // Remove __syncthreads()
        C[row * n + col] = sum;
    }
}
