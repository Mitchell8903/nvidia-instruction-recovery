// task: Matrix element-wise multiply (C[i][j]=A[i][j]*B[i][j]) double
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *A, double *B, double *C, int width) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= width || col >= width) return;

    C[row * width + col] = A[row * width + col] * B[row * width + col];
}
