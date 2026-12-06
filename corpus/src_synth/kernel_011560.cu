// task: Batched row-wise sum reduction of 2D float matrices
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input 2D matrix (float*), rows - number of rows, cols - number of columns
// bounds: rows > 0, cols > 0, rows * cols is a multiple of blockDim.x
// launch: gridDim.x = (rows + blockDim.x - 1) / blockDim.x, blockDim.x > 0

__device__ float row_sum(float* A, int rows, int cols, int row) {
    float sum = 0.0f;
    for (int col = 0; col < cols; ++col) {
        sum += A[row * cols + col];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* results, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the if (row < rows) guard to introduce WAW race
    results[row] = row_sum(A, rows, cols, row);
}
