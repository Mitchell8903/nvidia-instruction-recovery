// task: Fused GEMM with Bias addition and ReLU (C=max(0,A*B+Bias)) for float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix, B - input matrix, C - output matrix, Bias - bias vector
// bounds: A is m x k, B is k x n, C is m x n, Bias is 1 x n
// launch: gridDim.x = ceil(m / blockDim.x), gridDim.y = ceil(n / blockDim.y)
extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, const float* Bias, int m, int k, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        float result = 0.0f;
        for (int i = 0; i <= k; ++i) { // <-- Out-of-bounds write here
            result += A[row * k + i] * B[i * n + col];
        }
        result += Bias[col];
        C[row * n + col] = max(0.0f, result);
    }
}
