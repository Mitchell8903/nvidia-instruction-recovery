// task: Symmetric matrix-vector multiply (Y=A*X) float, using lower triangle
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A -> symmetric matrix in row-major order, X -> input vector, Y -> output vector
// bounds: A is n x n, X and Y are n elements
// launch: gridDim.x * blockDim.x = n

__device__ float dot_product(const float* A, const float* X, int n) {
    float sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        sum += A[j * n + blockIdx.x] * X[j];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* X, float* Y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) {  // Out-of-bounds READ introduced here
        Y[i] = dot_product(A, X, n);
    }
}
