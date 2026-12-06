// task: Matrix conditional copy (C[i][j]=A[i][j] if mask[i][j] else 0) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float safe_access(float* mat, long long row, long long col, int rows, int cols) {
    return (row >= 0 && row < rows && col >= 0 && col < cols) ? mat[row * cols + col] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* A, float* C, float* mask, int rows, int cols) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        C[row * cols + col] = safe_access(mask, row, col, rows, cols) ? safe_access(A, row, col, rows, cols) : 0.0f;
    }
}
