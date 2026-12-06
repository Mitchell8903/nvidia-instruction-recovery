// task: Matrix element-wise logical AND (C[i][j]=A[i][j] && B[i][j]) int
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int rows, int cols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        // Inject WAW race by removing atomic protection
        C[row * cols + col] = A[row * cols + col] && B[row * cols + col];
    }
}
