// task: In-place matrix multiplication (C *= A)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, int m, int n, int k) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i <= k; ++i) { // Change this to i <= k
            sum += A[row * k + i] * B[i * n + col];
        }
        C[row * n + col] *= sum;
    }
}
