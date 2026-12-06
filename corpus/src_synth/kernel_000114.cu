// task: Matrix element-wise square root (C[i][j]=sqrt(A[i][j])) float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix of floats, C - output matrix of floats, rows - number of rows in matrices, cols - number of columns in matrices
// bounds: 0 <= i < rows and 0 <= j < cols for all accesses to A and C
// launch: Grid stride loop over rows and cols

__device__ float safe_sqrt(float x) {
    return x > 0 ? sqrtf(x) : 0.0f;
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int rows, int cols) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long row = idx / cols;
    const long long col = idx % cols;

    if (row < rows && col < cols) {
        C[row * cols + col] = safe_sqrt(A[row * cols + col]); // OOB read here
    }
}
