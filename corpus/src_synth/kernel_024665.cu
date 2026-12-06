// task: Shared memory tiling for Xw matrix-vector multiplication (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: input vector of size n, w: weight matrix of size m x n, y: output vector of size m
// bounds: 0 <= i < m, 0 <= j < n, 0 <= k < n
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= n

__device__ float dotProduct(const float* x, const float* w, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += x[i] * w[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* x, const float* w, float* y, int m, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        extern __shared__ float s_w[];
        float sum = 0.0f;

        // Load tile of weights into shared memory
        for (int k = threadIdx.x; k < n; k += blockDim.x) {
            s_w[k] = w[row * n + k];
        }
        __syncthreads();

        // Perform dot product with the tile of weights and input vector
        sum = dotProduct(x, s_w, n);

        // Store result in output vector (out-of-bounds write)
        y[row * n + col + 1] = sum; // oob_write
    }
}
