// task: Compute element-wise product of two matrices (Hadamard product), double precision.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - pointer to input matrix A in device memory, B - pointer to input matrix B in device memory, C - pointer to output matrix C in device memory, rows - number of rows in matrices, cols - number of columns in matrices
// bounds: A and B must have the same dimensions, C must be able to hold the result of the product
// launch: 1D grid with block size that fits both dimensions

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < cols) {
        long long idx = static_cast<long long>(row) * cols + col;
        C[idx] = A[idx] * B[idx];
    }
}
