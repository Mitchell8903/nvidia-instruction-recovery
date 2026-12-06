// task: GEMM (float) with specialized medium tile sizes (e.g., 32x32)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float matmul(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int m, int n, int k) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            sum += matmul(A[row * k + i], B[i * n + col]);
        }
        C[row * n + col] = sum; // Removed __syncthreads() to introduce WAR race
    }
}
