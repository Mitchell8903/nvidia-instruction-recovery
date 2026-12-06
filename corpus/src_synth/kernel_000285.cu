// task: Matrix element-wise logical NOT (C[i][j]=!A[i][j]) int
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix, C - output matrix, rows - number of rows, cols - number of columns
// bounds: rows and cols are positive integers
// launch: gridDim.x * blockDim.x >= rows, gridDim.y * blockDim.y >= cols
extern "C" __global__ void kernel_entry(int* A, int* C, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col <= cols) {  // Out-of-bounds write vulnerability
        C[row * cols + col] = !A[row * cols + col];
    }
}
