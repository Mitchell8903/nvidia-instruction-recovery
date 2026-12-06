// task: Matrix-matrix multiply (C=A*B) float, A row-major, B row-major
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix in row-major order, size m x k
//         B - input matrix in row-major order, size k x n
//         C - output matrix in row-major order, size m x n
// bounds: m > 0, k > 0, n > 0
// launch: threads per block (16, 16), blocks per grid ((m+15)/16, (n+15)/16)
extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int m, int k, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            sum += A[row * k + i] * B[i * n + col];
        }
        C[row * n + col] = sum;
    }
}
