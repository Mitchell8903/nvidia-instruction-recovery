// task: Perform Cholesky decomposition of a symmetric positive definite matrix for float.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n*n) return;

    long long row = idx / n;
    long long col = idx % n;

    if (row < col) return; // Only upper triangular part needed

    float sum = 0.0f;
    for (long long k = 0; k <= col - 1; k++) {
        sum += A[row * n + k] * A[col * n + k];
    }

    if (row == col) {
        A[idx] = sqrt(A[idx] - sum); // Remove __syncthreads() here
    } else {
        A[idx] = (A[idx] - sum) / A[col * n + col];
    }
}
