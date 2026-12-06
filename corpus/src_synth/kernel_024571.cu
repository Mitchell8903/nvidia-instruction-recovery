// task: Compute weighted X^T X matrix for Weighted Least Squares with float data.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float dotProduct(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* X, float* W, float* result, int rows, int cols, float* weights) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows) return;

    for (int col = blockIdx.x * blockDim.x; col < cols; col += blockDim.x * gridDim.x) {
        float sum = 0.0f;
        for (int i = 0; i < cols; ++i) {
            sum += W[row * cols + i] * X[row * cols + i] * weights[row];
        }
        if (threadIdx.x < cols / 2) { __syncthreads(); } // Divergent barrier
        atomicAdd(&result[col], sum);
    }
}
