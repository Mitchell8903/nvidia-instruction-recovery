// task: FEM 2D sparse matrix transpose for CG solver (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float safe_access(float* mat, long long i, long long j, long long rows, long long cols) {
    if (i >= 0 && i < rows && j >= 0 && j < cols) {
        return mat[i * cols + j];
    } else {
        return 0.0f; // Assuming zero-padding for out-of-bounds access
    }
}

extern "C" __global__ void kernel_entry(float* A, float* At, long long rows, long long cols) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    long long col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < cols) {
        At[col * rows + row] = safe_access(A, row, col, rows, cols); // Race here
    }
}
