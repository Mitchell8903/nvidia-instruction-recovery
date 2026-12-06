// task: Matrix-vector multiplication with transpose (y = X^T v) for float data.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   X - input matrix, v - input vector, y - output vector
// bounds: X is m x n, v is 1 x n, y is 1 x m
// launch: gridDim.x = (m + blockDim.x - 1) / blockDim.x, blockDim.x > 0

__device__ float dotProduct(float* a, float* b, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* X, float* v, float* y, int m, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        float sum = dotProduct(&X[idx], v, n);
        atomicAdd(&y[idx], sum);
    }
}
