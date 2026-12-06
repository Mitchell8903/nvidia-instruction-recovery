// task: Matrix-vector product with strided access to X (Y=A*X) float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A (float*): input matrix, size [m * n]
//         X (float*): input vector, size [n * strideX]
//         Y (float*): output vector, size [m * strideY]
// bounds: m > 0, n > 0, strideX > 0, strideY > 0
// launch: gridDim.x = ceil(m / blockDim.y), blockDim.y = min(m, blockDimLimit)
extern "C" __global__ void kernel_entry(float* A, float* X, float* Y, int m, int n, int strideX, int strideY) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m) return;

    float sum = 0.0f;
    for (int col = 0; col < n; ++col) {
        int A_idx = row * n + col;
        int X_idx = col * strideX;
        sum += A[A_idx] * X[X_idx]; // No change here
    }
    Y[row * strideY] = sum; // No change here
}
