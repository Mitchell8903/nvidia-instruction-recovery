// task: Matrix scale (B[i][j]=alpha*A[i][j]) float
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *A, float *B, float alpha, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(rows * cols)) return;

    int row = idx / cols;
    int col = idx % cols;

    B[row * cols + col] = alpha * A[row * cols + col];
}
