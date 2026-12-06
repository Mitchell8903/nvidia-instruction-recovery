// task: Warp-level GEMM (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix, B - input matrix, C - output matrix
// bounds: A is m x k, B is k x n, C is m x n
// launch: (m + 31) / 32 * (n + 31) / 32 blocks, each block computes a single element of C

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int m, int k, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= m || col >= n) return;

    float sum = 0.0f;
    for (int i = 0; i <= k; ++i) { // Change from i < k to i <= k
        sum += A[row * k + i] * B[i * n + col];
    }

    C[row * n + col] = sum;
}
