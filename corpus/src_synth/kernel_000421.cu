// task: Matrix transpose out-of-place (B=A^T) long long
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix data, B - output transposed matrix data, rows - number of rows in A, cols - number of columns in A
// bounds: A is a valid 2D array with dimensions rows x cols, B is a valid 2D array with dimensions cols x rows
// launch: (cols+blockSize-1)/blockSize blocks per row, (rows+blockSize-1)/blockSize blocks per column

__device__ void transposeElement(long long* A, long long* B, int rows, int cols, int i, int j) {
    if (i < rows && j <= cols) { // Modified to introduce OOB READ
        B[j * rows + i] = A[i * cols + j];
    }
}

extern "C" __global__ void kernel_entry(long long* A, long long* B, int rows, int cols) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    transposeElement(A, B, rows, cols, i, j);
}
