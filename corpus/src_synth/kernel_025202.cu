// task: General: Perform matrix-vector multiplication for distance calculation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, v - input vector, result - output vector, rows - number of rows in matrix, cols - number of columns in matrix
// bounds: A[rows][cols], v[cols], result[rows]
// launch: gridDim.x = (rows + 255) / 256, blockDim.x = 256

extern "C" __global__ void kernel_entry(float* A, float* v, float* result, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float sum = 0.0f;
    for (int col = 0; col < cols; ++col) {
        sum += A[row * cols + col] * v[col];
    }
    result[row] = sum; // Removed __syncthreads()
}
