// task: Matrix column-wise variance (vector B[j]=var(A[:,j])) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float calculate_variance(float* A, int rows, int cols, int j) {
    float sum = 0.0f;
    for (int i = 0; i < rows; ++i) {
        sum += A[i * cols + j];
    }
    float mean = sum / rows;

    sum = 0.0f;
    for (int i = 0; i < rows; ++i) {
        float diff = A[i * cols + j] - mean;
        sum += diff * diff;
    }

    return sum / rows;
}

extern "C" __global__ void kernel_entry(float* A, float* B, int rows, int cols) {
    const int col_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // WAW Data Race Injection: Replace atomicAdd with plain non-atomic write
    // Original line: atomicAdd(&B[col_idx], calculate_variance(A, rows, cols, col_idx));
    B[col_idx] = calculate_variance(A, rows, cols, col_idx);
}
