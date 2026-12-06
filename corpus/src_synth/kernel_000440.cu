// task: Matrix element-wise reciprocal with zero check (C[i][j]=A[i][j]==0 ? 0 : 1.0/A[i][j]) float
// injection_type: safe

#include <cuda_runtime.h>

__device__ float safeReciprocal(float value) {
    return value == 0.0f ? 0.0f : 1.0f / value;
}

extern "C" __global__ void kernel_entry(float* A, float* C, int rows, int cols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        const int idx = row * cols + col;
        C[idx] = safeReciprocal(A[idx]);
    }
}
