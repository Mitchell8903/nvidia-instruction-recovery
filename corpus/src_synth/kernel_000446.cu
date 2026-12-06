// task: Matrix-vector multiply (Y=A*X) where X is implicitly broadcast across columns float
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float dotProduct(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* X, float* Y, int m, int n) {
    const long long row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m) {
        return;
    }

    for (long long col = blockIdx.x * blockDim.x; col < n; col += blockDim.x) {
        Y[row * n + col] = dotProduct(&A[row * n], &X[col], n);
    }
}
