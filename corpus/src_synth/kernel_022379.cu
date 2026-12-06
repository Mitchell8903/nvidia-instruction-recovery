// task: Calculate visibility (inverse distance) matrix (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix, n - size of the square matrix
// bounds: A is a valid pointer to an n x n matrix in global memory
// launch: At least one block with at least one thread

__device__ float calculateDistance(int i, int j, const float* A, int n) {
    long long idx = (long long)i * n + j;
    return 1.0f / sqrt(A[idx] * A[idx]);
}

extern "C" __global__ void kernel_entry(float* output, const float* A, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < n && col < n) {
        float distance = calculateDistance(row, col, A, n);
        output[row * n + col] = distance;
    }
}
