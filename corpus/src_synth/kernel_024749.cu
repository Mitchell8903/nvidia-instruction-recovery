// task: Compute X^T * diag(W) * X for Iteratively Reweighted Least Squares (IRLS) float.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args: X (input matrix), W (diagonal weight vector), Y (output vector)
// bounds: X is m x n, W is n, Y is m
// launch: block size 256, grid size ((m + 255) / 256) * ((n + 255) / 256)

__device__ float matmul(const float* X, const float* W, int m, int n, int idx) {
    float sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (idx >= m || j >= n) continue;
        sum += X[idx * n + j] * W[j];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* X, const float* W, float* Y, int m, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;

    Y[row] = matmul(X, W, m, n, row);  // Removed __syncthreads() here
}
