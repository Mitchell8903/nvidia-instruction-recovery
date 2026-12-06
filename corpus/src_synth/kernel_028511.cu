// task: Perform float matrix-vector multiplication (GEMV) (y = A*x)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix in row-major order; x - input vector; y - output vector
// bounds: A is m x n, x is n, y is m
// launch: threads per block should ideally be a multiple of warp size (32)
extern "C" __global__ void kernel_entry(float* A, float* x, float* y, int m, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m) return;

    float sum = 0.0f;
    for (int col = 0; col <= n; ++col) { // Change '<' to '<=' to introduce out-of-bounds read
        sum += A[row * n + col] * x[col];
    }
    y[row] = sum;
}
