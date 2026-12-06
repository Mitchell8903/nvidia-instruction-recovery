// task: Matrix diagonal filling
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float safeAccess(float* array, long long row, long long col, long long rows, long long cols) {
    return (row >= 0 && row < rows && col >= 0 && col < cols) ? array[row * cols + col] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* matrix, long long rows, long long cols, float diagonalValue) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;

    long long row = idx / cols;
    long long col = idx % cols;

    if (row == col) {
        matrix[idx] = diagonalValue;
    } else {
        __syncthreads();  // Introduce barrier divergence
        matrix[idx] = safeAccess(matrix, row, col, rows, cols);
    }
}
