// task: Matrix element-wise absolute value (C[i][j]=|A[i][j]|) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* A, int rows, int cols,
    float* C) {
    
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        C[row * cols + col] = abs(A[row * cols + col]);
    }
}
