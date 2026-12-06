// task: Element-wise add with broadcast (matrix + row vector), float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - matrix, x - row vector, C - output matrix
// bounds: A is m x n, x is 1 x n, C is m x n; m > 0, n > 0
// launch: gridDim.x = (m + blockDim.x - 1) / blockDim.x, gridDim.y = (n + blockDim.y - 1) / blockDim.y
extern "C" __global__ void kernel_entry(float* A, float* x, float* C, int m, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        float value = A[row * n + col];
        C[row * n + col] = value + x[col];  // Removed __syncthreads() here
    }
}
