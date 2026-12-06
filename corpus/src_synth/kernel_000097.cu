// task: Matrix copy using __ldg for input A (B=A) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void copy(float* A, float* B, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        B[row * cols + col] = __ldg(&A[row * cols + col]); // WAW race here
    }
}

extern "C" __global__ void kernel_entry(float* A, float* B, int rows, int cols) {
    copy(A, B, rows, cols);
}
