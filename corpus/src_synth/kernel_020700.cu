// task: Batched matrix multiplication (C_b=A_b*B_b) with float precision
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int m, int n, int k) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i <= k; ++i) { // Change '<' to '<='
            sum += A[row * k + i] * B[i * n + col];
        }
        C[row * n + col] = sum;
    }
}
