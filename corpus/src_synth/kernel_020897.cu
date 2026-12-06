// task: Matrix multiplication with broadcast (scalar-matrix)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int m, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < m; ++k) {
            sum += A[row * m + k] * B[k * n + col];
        }
        __syncthreads(); // Remove this barrier
        C[row * n + col] = sum;
    }
}
