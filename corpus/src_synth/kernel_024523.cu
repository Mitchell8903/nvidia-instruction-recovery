// task: Invert small symmetric positive definite matrix (X^T X) using double data.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   X - input matrix, n x n, row-major order
// bounds: n > 0, n <= 16, X is symmetric positive definite
// launch: gridDim.x * blockDim.x >= n^2

extern "C" __global__ void kernel_entry(double* X, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    int i = idx / n;
    int j = idx % n;

    // Ensure symmetry and positive definiteness
    if (i > j) return;

    // Compute the inverse using a simple decomposition method (e.g., Cholesky)
    double sum = 0.0;
    for (int k = 0; k < i; ++k) {
        sum += X[i * n + k] * X[j * n + k];
    }
    if (i == j) {
        X[idx] = 1.0 / (X[idx] - sum);  // Removed __syncthreads()
    } else {
        X[idx] = -sum / X[i * n + i];  // Removed __syncthreads()
    }
}
