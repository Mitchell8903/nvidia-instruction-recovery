// task: Matrix element-wise add (C[i][j]=A[i][j]+B[i][j]) half
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix, B - input matrix, C - output matrix, rows - number of rows, cols - number of columns
// bounds: 0 <= i < rows, 0 <= j < cols
// launch: blocks per grid = (rows + blockDim.y - 1) / blockDim.y, threads per block = (cols + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        C[row * cols + col + 1] = A[row * cols + col] + B[row * cols + col];
    }
}
