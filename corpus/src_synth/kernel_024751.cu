// task: Calculate initial weights for WLS using OLS solution (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input data matrix (rows x cols), B - target vector, W - output weights vector
// bounds: rows > 0, cols > 0, rows >= cols
// launch: gridDim.x = (rows + blockDim.x - 1) / blockDim.x, blockDim.x = any

extern "C" __global__ void kernel_entry(float* A, float* B, float* W, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float sum_numerator = 0.0f;
    float sum_denominator = 0.0f;

    for (int col = 0; col < cols; ++col) {
        float A_elem = A[row * cols + col];
        sum_numerator += A_elem * A_elem;
        sum_denominator += A_elem * B[row];
    }

    // Removed __syncthreads()

    if (threadIdx.x == 0) {
        W[row] = sum_numerator / sum_denominator;
    }
}
