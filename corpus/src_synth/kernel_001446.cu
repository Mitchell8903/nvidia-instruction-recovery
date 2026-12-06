// task: Fused matrix-vector multiplication for LSTM input gate with shared memory for W_xi (float32).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float matmul(float* A, float* B, int rowsA, int colsA, int colsB) {
    float result = 0.0f;
    for (int k = 0; k < colsA; ++k) {
        result += A[rowsA * k + blockIdx.x] * B[k * colsB + threadIdx.x];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* X, float* W_xi, float* Z, int m, int n, int l) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * l) {
        int row = idx / l;
        int col = idx % l;
        Z[row * l + col] = matmul(X + row * n, W_xi + col * n, 1, n, n);
    }
}
