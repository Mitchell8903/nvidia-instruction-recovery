// task: Dense layer forward pass (GEMM) (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A (input matrix), B (weight matrix), C (output matrix)
// bounds: A is m x k, B is k x n, C is m x n
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= n

__device__ double matmul(double a, double b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(
    const double* A,
    const double* B,
    double* C,
    int m,
    int k,
    int n
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) {
            if (threadIdx.x % 2 == 0) { // Divergent condition
                __syncthreads();
            }
            sum += matmul(A[row * k + i], B[i * n + col]);
        }
        C[row * n + col] = sum;
    }
}
