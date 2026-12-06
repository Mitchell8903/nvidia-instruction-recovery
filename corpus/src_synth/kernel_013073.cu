// task: Transpose and multiply matrix with vector (y=A^T*x) for float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args: A - input matrix, x - input vector, y - output vector
// bounds: A is m x n, x is n x 1, y is m x 1
// launch: grid size (m/32+1) x (n/32+1), block size 32 x 32

__device__ float safe_access(float* mat, long long row, long long col, long long stride) {
    return (row < 0 || col < 0 || row >= stride || col >= stride / row) ? 0.0f : mat[row * stride + col];
}

extern "C" __global__ void kernel_entry(float* A, float* x, float* y, int m, int n) {
    long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < m) {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            sum += safe_access(A, i, idx, n);
        }
        y[idx] = sum * x[idx]; // Removed __syncthreads() here
    }
}
