// task: Matrix fill with constant (A[i][j]=val) half
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - output matrix, val - value to assign, rows - number of rows in matrix, cols - number of columns in matrix
// bounds: 0 <= i < rows, 0 <= j < cols
// launch: grid-stride loop over all elements

__device__ void assignValue(float* A, float val, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        A[row * cols + col] = val;  // Removed __syncthreads()
    }
}

extern "C" __global__ void kernel_entry(float* A, float val, int rows, int cols) {
    assignValue(A, val, rows, cols);
}
