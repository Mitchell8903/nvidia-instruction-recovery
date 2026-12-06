// task: Form dense Hessian for a small bundle adjustment problem (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix (float*), m - rows, n - cols, hess - output Hessian (float*)
// bounds: m and n are positive integers
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= n

__device__ float dotProduct(const float* a, const float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, int m, int n, float* hess) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        hess[row * n + col] = dotProduct(&A[row * n], &A[col * n], n);
    }
}
