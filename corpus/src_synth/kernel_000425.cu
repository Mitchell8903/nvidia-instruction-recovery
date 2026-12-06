// task: Matrix element-wise maximum with another matrix (C[i][j]=max(A[i][j], B[i][j])) double
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * width) return;

    int row = idx / width;
    int col = idx % width;

    // Out-of-bounds read: accessing 'A[row * width + col + 1]'
    C[row * width + col] = max(A[row * width + col + 1], B[row * width + col]);
}
