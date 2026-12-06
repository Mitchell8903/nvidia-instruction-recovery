// task: Texture cache optimization for reading X matrix in Xw multiplication (float).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* X, float* w, float* y, int n, int m) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    float result = 0.0f;
    for (int col = 0; col < m; ++col) {
        result += X[row * m + col] * w[col];
    }
    y[row] = result;
}
