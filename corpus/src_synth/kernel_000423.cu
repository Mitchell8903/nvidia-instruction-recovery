// task: Matrix element-wise maximum with another matrix (C[i][j]=max(A[i][j], B[i][j])) float
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int rows, int cols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        const int idx = row * cols + col;
        C[idx] = max(A[idx], B[idx]); // OOB write: change to C[idx + 1]
    }
}
