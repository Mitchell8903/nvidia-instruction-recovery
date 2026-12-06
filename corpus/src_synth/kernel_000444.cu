// task: Matrix transpose (B=A^T) double, for non-power-of-2 dimensions
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix, B - output matrix, rows - number of rows in A, cols - number of columns in A
// bounds: rows and cols are non-negative integers
// launch: gridDim.x * blockDim.x should be at least rows * cols

extern "C" __global__ void kernel_entry(double* A, double* B, int rows, int cols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col <= cols) {  // Modified line: changed '<' to '<='
        B[col * rows + row] = A[row * cols + col];
    }
}
