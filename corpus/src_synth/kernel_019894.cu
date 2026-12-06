// task: Dense matrix-vector multiplication (float, y=A*x, coalesced access).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* y, const float* A, const float* x, int m, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; ++k) {
            sum += A[row * n + k] * x[k];
        }
        y[row * n + col] = sum; // Removed __syncthreads() here
    }
}
