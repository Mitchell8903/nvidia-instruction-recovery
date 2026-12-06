// task: FEM matrix-vector product for dense matrix (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix, x - input vector, y - output vector
// bounds: A is m x n, x is n x 1, y is m x 1
// launch: gridDim.x = (m + blockDim.x - 1) / blockDim.x, blockDim.x = 256
extern "C" __global__ void kernel_entry(float* A, float* x, float* y, int m, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m) {
        float sum = 0.0f;
        for (int col = 0; col <= n; ++col) { // Out-of-bounds write here
            sum += A[row * n + col] * x[col];
        }
        y[row] = sum;
    }
}
